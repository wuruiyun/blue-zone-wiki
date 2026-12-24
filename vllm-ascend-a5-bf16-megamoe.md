# A5 BF16 MegaMoE 适配详设

[PR #27863](https://github.com/vllm-project/vllm-ascend/pull/27863) · PR 前 `3ece43108` · PR 后 `4f69eb0a2` · vLLM `c966421b`

**方案概述**　A5 采用堆叠 ND，前向复用 A3 的选路、权重封装和 CANN 调用。A5 需要在加载时保留原始 BF16 权重，并在复用通信缓冲区前检查模式。

## 一、方案原理

### 1.1 CANN 提供的 A3 与 A5 BF16 MegaMoE 接口差异

CANN 在 A3 和 A5 上提供同一组 Torch 接口。`get_symm_buffer_for_mega_moe()` 创建跨卡通信缓冲区，`mega_moe()` 接收上层选出的专家编号和路由权重，执行 **Dispatch → W13 → 激活 → W2 → Combine**。本 PR 只接入路由专家，共享专家仍单独计算。

下表对比 CANN 对 BF16 路由专家的权重形状、权重列表和存储格式的要求。`E` 为每卡的路由专家数，`H` 为隐藏维度，`I` 为门控激活后的中间维度。

| CANN 参数或能力 | A3 BF16 | A5 BF16 |
| --- | --- | --- |
| **W13 权重方向**（gate + up） | **`[H, 2I]`** | **`[2I, H]`** |
| **W2 权重方向**（down） | **`[I, H]`** | **`[H, I]`** |
| **权重格式** | **ND** | **ND 或 NZ** |
| 逐专家权重列表 | ✅ | ✅ |
| **三维堆叠权重** | **❌** | **✅** |
| `x_active_mask` | 支持 INT8 掩码 | 必须为 `None` |

模型加载后的 W13 和 W2 分别为 `[E, 2I, H]` 和 `[E, H, I]`。A3 要求单专家矩阵按 `[输入, 输出]` 排列，因此要交换最后两维。A5 要求 `[输出, 输入]`，与原始权重一致，可以直接保留。

### 1.2 四种实现方案对比

A5 的四种方案都无需转置。**堆叠或逐专家**决定如何把权重交给 CANN，**ND 或 NZ** 决定矩阵按普通稠密格式还是分块格式存储。同一组的 W13、W2 必须使用相同格式。

| A5 方案 | 权重加载处理 | 可以复用的实现 | 额外开销 | 修改复杂度 |
| --- | --- | --- | --- | --- |
| **堆叠 ND（采用）** | 保留两个原始参数 | 原有单元素列表封装和 BF16 前向 | 无拆分、复制或格式转换 | **最低** |
| 逐专家 ND | 按 E 维拆分，跳过 A3 的转置 | A3 的 `unbind + clone` 和列表分支 | 按 A3 做法复制 2E 个矩阵 | 低 |
| 堆叠 NZ | W13、W2 各转一次 NZ | 与堆叠 ND 相同的封装和前向 | 两次整组格式转换 | 中 |
| 逐专家 NZ | 拆分、复制，再逐专家转 NZ | 可借鉴 A5 MXFP 的拆分流程，需另做 BF16 转换 | 逐专家分配及格式转换 | 高 |

修改复杂度按需要新增的权重处理逻辑估计。**选择 ND 的主要原因是复用现有代码。** 保留原始参数后，已有的 `get_fused_mc2_weights()` 就能生成 CANN 所需的权重列表，加载阶段也无需增加 BF16 专用的 NZ 转换。

### 1.3 堆叠 vs 逐专家

以 A5 上的 Qwen4-35B-A3B 为例，固定使用 ND。模型有 256 个路由专家，EP4 时每卡 64 个。两种方案的区别是把专家维度放在张量内部，还是拆到列表中。

| 每卡每层 | 堆叠 ND | 逐专家 ND（沿用 A3 的拆分方式） |
| --- | --- | --- |
| W13 | 1 个 `[64, 1024, 2048]` | 64 个 `[1024, 2048]` |
| W2 | 1 个 `[64, 2048, 512]` | 64 个 `[2048, 512]` |
| 传入的权重张量总数 | 2 | 128 |
| 权重数据量 | 384 MiB | 384 MiB |
| 加载时的额外复制 | 0 次 | 128 次，共 384 MiB |
| 每层前向调用 MegaMoE | 1 次 | 1 次 |

**加载时。** 下面用 W13 示意 A5 的两种组织方式，W2 同理。逐专家列表可以在加载时创建并缓存。堆叠直接引用原参数，省去这一步分配和复制。

```python
# 堆叠 ND
stacked = [layer.w13_weight]

# 逐专家 ND，沿用 A3 的拆分方式，但保留 A5 的矩阵方向
per_expert = [w.clone() for w in layer.w13_weight.data.unbind(dim=0)]
```

**推理时。** 在 Eager 模式下，CANN 会逐张量检查设备和数据类型。堆叠把检查对象从 128 个降到 2 个。进入 NPU 内核后，堆叠通过基地址加偏移定位专家权重，逐专家按专家编号查地址，随后使用同一套 BF16 矩阵计算。

因此，堆叠的主要收益是**减少加载复制和 Eager 调用开销**。`unbind` 本身只产生视图，复制来自 `clone`。如果逐专家方案只用视图，也能省掉复制。图回放时主机侧差距可能缩小，本次没有实测堆叠相对逐专家的吞吐提升。

## 二、代码设计

### 2.1 A3 的调用流程与 A5 的复用范围

下图以已启用 CANN MegaMoE 的 BF16 主模型为例。左侧是 A3，右侧是 A5。**蓝色**表示两端共用的逻辑，**灰色**表示已有分支，**绿色**标出本 PR 为 A5 增加处理的位置。

```mermaid
flowchart TB
    L["共用 · process_weights_after_loading()<br/>检查是否启用 CANN MegaMoE"]
    L --> A["A3 · 原有加载方式<br/>转置 W13、W2，再按专家拆分复制"]
    L --> B["A5 · 本 PR 新增<br/>校验后提前返回，保留三维 ND 权重"]
    A --> T["复用 A3 前向 · 选择 FUSED_MC2 并完成 Top-K<br/>quant_method.apply() → fused_experts()"]
    B --> T
    T --> W["共用 · get_fused_mc2_weights()"]
    W --> P["A3 · 沿用已有列表<br/>每组 E 个二维张量"]
    W --> Q["A5 · 复用原有 else 分支<br/>每组一个三维张量，列表长度为 1"]
    P --> M["共用 · _apply_cann_mega_moe()<br/>解析 BF16 参数，管理通信缓冲区"]
    Q --> M
    M --> X["A3 · 原有行为<br/>按需传入 INT8 掩码"]
    M --> Y["A5 · 新增缓冲区复用前的模式检查<br/>沿用 x_active_mask = None"]
    X --> O["共用 · self.mega_moe() 调用 CANN<br/>Dispatch → 专家 FFN → Combine"]
    Y --> O
    O --> Z["共用 · 返回输出和各专家 token 数<br/>finalize() 处理路由专家输出"]
    classDef common fill:#e8f1ff,stroke:#4b75ae,color:#123d70
    classDef original fill:#f6f8fb,stroke:#899fb4,color:#263e54
    classDef added fill:#dcf6ed,stroke:#16816a,color:#064b40,stroke-width:2px
    class L,T,W,M,O,Z common
    class A,P,Q,X original
    class B,Y added
```

### 2.2 权重加载为何要在转置前区分 A3 和 A5

**A3 原有流程。** 基线代码先统一转置 W13 和 W2，再沿专家维度执行 `unbind + clone`，生成 `w13_weight_list` 和 `w2_weight_list`。每个列表保存 E 个二维 ND 张量。

**A5 需要补充的处理。** 原流程在区分硬件之前就做了转置，A5 即使保留三维张量，最后两维也已经颠倒。本 PR 在 `hardware_profile.py` 为 A5 声明 `CANN_MEGAMOE_STACKED_BF16`，将布局选择移到转置之前。

**本 PR 修改后的代码**（`routed_experts.py`，第 143–154 行，省略注释）

```python
enable_fused_mc2 = get_ascend_config().enable_fused_mc2
force_nz = split_experts = False
if enable_fused_mc2:
    config = get_current_vllm_config()
    if not use_cann_megamoe(config):
        force_nz = True
    elif not get_current_hardware_profile().supports(HardwareCapability.CANN_MEGAMOE_STACKED_BF16):
        split_experts = True
    elif get_mrv2_draft_routing_config() is None and config.model_config.runner_type != "draft":
        self._validate_stacked_bf16_megamoe(layer)
        return
```

- **A3** 没有堆叠 BF16 能力，设置 `split_experts=True`，继续执行原有转置和拆分。
- **A5 主模型** 检查权重为 BF16、专家无偏置、使用支持的 SwiGLU 或 SiTU 激活，且路由权重作用于专家输出。校验通过后，`return` 只结束权重后处理，保留原始三维 ND 参数。推理仍按下节执行。
- **其他路径** 关闭融合时跳过这段判断。普通融合 MC2 仍强制转 NZ，A5 非量化草稿层走普通 MoE。A5 量化层继续使用各自的权重加载方法。

### 2.3 两种权重如何复用同一条前向路径

**共用选路。** 用户配置 `enable_fused_mc2=2` 后，配置层将内部开关归一为 `1`，并单独记录算子包是否可用。满足使能条件时，前向上下文选择 `FUSED_MC2` 并设置 `use_mega_moe=True`。路由层算出 Top-K 专家编号与路由权重后，调用 `quant_method.apply()`，以 `QuantType.NONE` 进入 `FusedMC2CommImpl.fused_experts()`。

**共用权重封装。** 下面两行来自 PR 前已有的 `get_fused_mc2_weights()`，本 PR 保持不变。

```python
w1 = w13_weight_list if isinstance(w13_weight_list, list) else [layer.w13_weight]
w2 = w2_weight_list if isinstance(w2_weight_list, list) else [layer.w2_weight]
```

A3 加载时已建好逐专家列表，直接传给 CANN。A5 保留了原参数，没有创建逐专家列表，因此走原有 `else` 分支，把每个三维张量包装成长度为 1 的列表。**两端传给 CANN 的都是 W13 和 W2 两个列表，因此可以共用后续调用。**

### 2.4 复用通信缓冲区时，A5 多检查了什么

`_apply_cann_mega_moe()` 复用 A3 已有的 BF16 参数映射，即 `QuantType.NONE → (0, None, None)`。各卡通过通信缓冲区交换 token。原有逻辑在尚未分配缓冲区时调用 `get_symm_buffer_for_mega_moe()` 创建它，之后的调用共用这块内存。A3 和 A5 都沿用这套机制。

**本 PR 新增 A5 的模式检查。** BF16 直通使用模式 0，MXFP 使用模式 4，两者通信数据的大小不同。如果已有缓冲区的模式与当前层不一致，插件在调用算子前报错。A3 继续按原逻辑设置参数。

掩码处理沿用原有硬件差异。A3 按需传 INT8 掩码，A5 传 `None`。两端共用 `self.mega_moe()`，返回路由专家输出和每个专家的 token 数，再由 `finalize()` 处理路由输出。

## 三、使能方式

### 3.1 启动配置

以 A5 四卡为例，`MODEL_PATH` 指向非量化 BF16 MoE 模型。将以下关键参数合并到模型原有启动命令，保留其他模型专用配置。

```bash
vllm serve "$MODEL_PATH" \
  --dtype bfloat16 \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --additional-config '{"enable_fused_mc2": 2}'
```

- 需要 MTE 拓扑，以及支持 A5 A16W16 的 CANN 和 `cann_ops_transformer`。实测版本分别为 `9.3.0.P253` 和 `1.0.0`。
- 沿用插件的 EP 选路条件和模型维度检查。启用专家并行，EP 规模为 2–64，专家总数能被 EP 规模整除，不启用 LoRA。
- `enable_fused_mc2=2` 请求 CANN MegaMoE，`1` 选择普通融合 MC2，`0` 关闭融合。FP16 或非 MTE 拓扑请显式设为 `0`。

### 3.2 使能后的精度验证

使用 Qwen4-35B-A3B、Ascend 950DT 四卡、TP4 / EP4、BF16 和 `FULL_DECODE_ONLY`。两组只切换 `enable_fused_mc2`，每轮独立启动，运行相同的 `math_prm800k_500`。并发 32，temperature 0，seed 42，最大输出 8192 token。使用 math-verify 0.8.0 原始判分，按轮等权平均。

| 轮次 | 普通 MoE（0） | 堆叠 ND MegaMoE（2） | 准确率变化 |
| --- | ---: | ---: | ---: |
| 第 1 轮 | 473/500（94.6%） | 468/500（93.6%） | −1.00 个百分点 |
| 第 2 轮 | 469/500（93.8%） | 474/500（94.8%） | +1.00 个百分点 |
| 第 3 轮 | 470/500（94.0%） | 480/500（96.0%） | +2.00 个百分点 |
| **三轮平均** | **94.13%** | **94.80%** | **+0.67 个百分点** |

开启组四个 rank 均确认调用 CANN MegaMoE，两份权重为 ND，列表长度均为 1，`dispatch_quant_mode=0`。3,000 次作答无请求失败、无重试，两组各有 11 次达到输出上限，全部计分。**本次未观察到持续的精度下降**，单轮差值在 −1.00 到 +2.00 个百分点之间，不能据此认定稳定提升。
