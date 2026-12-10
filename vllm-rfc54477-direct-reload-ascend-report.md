# RFC #54477 权重热更新（direct reload）：vllm-ascend 适配工作总结

## 1. 背景

强化学习的训练侧每一轮都会产出一份新的权重。推理侧不能停机等训练结束：它要一边服务线上请求，一边在训练完成一轮后把权重换成最新的那份，换完之后的行为必须与"直接用这份新权重启动一个推理实例"一致。这个动作一轮训练里要发生几次到几十次，而且越来越多是训练与推理共卡——推理先休眠让出显存，训练跑完再唤醒、把新权重灌进去。因此更新过程必须同时保证结果对、图不变、代价可控：更新期间多占一份权重，共卡场景就可能因为差几百兆显存直接失败。

旧机制（layerwise）的做法是逐层重建：把模型拆成层，每层重新加载权重、重新做一遍加载后处理（转置、打包、量化、融合、算派生量），再塞回原来的位置。它的代价与模型规模同向增长——每层重建都要新建临时参数，这份临时量在"新参数已分配、旧参数还没释放"的窗口里是双份。模型越大、层数越多、单层权重越重，这个窗口里的峰值就越高，大模型与共卡场景下很容易 OOM。此外，由权重算出来的那些被算子直接读取的量指向的是上一轮的临时参数，重建之后没有人负责把它们指回来，输出用旧值却不报错；层与层之间的收尾又依赖 loader 上报，某层只加载一半就收尾就是静默的数值错位。

```mermaid
flowchart TB
  subgraph L["layerwise：逐层重建"]
    l0["第 i 层：加载权重"]
    l1["重跑该层后处理"]
    l2["分配新的运行张量<br/>旧张量到该层收尾才释放"]
    l3{"还有下一层"}
    l4["更新完成"]
    l0 --> l1
    l1 --> l2
    l2 --> l3
    l3 -->|"是"| l0
    l3 -->|"否"| l4
    l2 -.-> lm["峰值随层数与单层权重增长<br/>大模型 / 共卡下容易 OOM"]
  end
  subgraph D["direct：原地改写"]
    d0["start：整模型一次性视图回退"]
    d1["load：按桶把新字节原地写入"]
    d2["finish：整段重跑后处理"]
    d3["更新完成"]
    d0 --> d1
    d1 --> d2
    d2 --> d3
    d1 -.-> dm["不新建层内副本<br/>峰值与层数无关"]
  end
```

direct reload 换了一个方向：不重建，原地改写。开始更新时把每个张量按冷启动记录的布局重新解释回 checkpoint 视图，让模型自己的 loader 把新字节写进模型已有的显存；更新结束时再把加载后处理整段重跑一遍，把运行布局与派生量按新权重重新算出来。它正好对应前面那三条要求：

- **结果对**：后处理整段重跑（而不是跳过或增量补），用的就是冷启动那条路径。
- **图不变**：写入的是模型已有的显存，图里记录的地址一个都没变，不需要重新捕获。
- **代价可控**：不再逐层新建临时参数，更新期间只多出接收缓冲与少量转置临时量，峰值与层数无关。

要做到这三点，前提是两件事同时成立：更新后的模型等价于用新权重冷启动；已捕获的图所引用的地址跨轮不变。第 2 章讲上游是怎么保证的，第 3 章讲 Ascend 侧哪些地方还保证不了、怎么补。

---

## 2. direct reload 方案

### 2.1 总览

开关是 `VLLM_RELOAD_MODE`（`vllm/envs.py`）：`layerwise` 走逐层重建，`direct` 走原地重载，`auto` 则按模型与配置自动判定——引擎带权重更新配置、模型与配置都支持时走 direct，不满足时回退 layerwise 并记录原因。**当前上游的默认值已经是 `auto`**，也就是说权重更新引擎默认就走 direct，不再需要显式打开。它与传输通道正交，HCCL、IPC、磁盘都走同一组 `start → load → finish`。

一句话概括：direct 把新 checkpoint 字节写进正在服务的模型已有的 storage，再按冷启动的同一套后处理原地重算一遍，已捕获的图不重新捕获。

```mermaid
flowchart LR
  subgraph C1["冷启动（一次）"]
    direction TB
    a1["load_weights 加载 A<br/>仍是 checkpoint 布局"] --> a2["记录每个张量的 checkpoint 布局"]
    a2 --> a3["加载后处理<br/>转运行布局，地址从此固定"]
    a3 --> a4["捕获计算图"]
  end
  subgraph C2["每轮更新（N 次）"]
    direction TB
    b1["start：参数指回 checkpoint 视图"] --> b2["update × N<br/>模型自己的 loader 原地写入 B"]
    b2 --> b3["finish：同步 → 整段重跑后处理"]
    b3 --> b4["派生量原位刷新<br/>同一张图读 B"]
  end
  a4 ==> b1
  b4 -.->|"下一轮"| b1
```

读图要点：

- 冷启动建立三个参照系：布局（记录下来的 checkpoint 布局）、地址（后处理之后的 storage）、消费者（捕获的图）。每轮只做两件事——换字节、按参照系重算。
- start 到 finish 成功之间不能推理：这期间模型里是 checkpoint 布局的字节，算子读它得到的是完全错误的数。
- 失败不回滚：finish 在开头就消费掉本轮标记，失败后只能开一轮完整更新，不能重试同一个 finish。

对调用方只有三段接口：

| 阶段 | 入口 | 调用方义务 |
| --- | --- | --- |
| start | `start_weight_update` | 先暂停推理、排空在途请求 |
| update × N | `update_weights` | 按 checkpoint 名称发全量、checkpoint 格式张量 |
| finish | `finish_weight_update` | 成功前保持暂停；失败则开新一轮完整更新 |

关键函数按调用时机分组：

| 时机 | 函数 | 干什么 |
| --- | --- | --- |
| 冷启动 | 记录 checkpoint 布局 | 在后处理之前给每个可加载张量记下布局与加载器属性，作为 start 的参照系 |
| 冷启动 | 加载后处理 | 转置、打包、量化、融合、算派生量；运行布局与地址从此固定 |
| 冷启动 | 模型级收尾 | 子模块优先遍历、无参 module 钩子、共享子模块去重 |
| 每轮 start | `begin_direct_reload` | 把被改过布局的张量按记录建回 checkpoint 视图、恢复加载器属性；校验通过后才动模型 |
| 每轮 update | `model.load_weights` | 唯一写字节的实现：分片、TP 切片、绑权、专家索引都在这里 |
| 每轮 finish | `finish_direct_reload` | 消费 start、设备同步、清一次性标记，然后整段重跑后处理 |

默认切到 `auto` 之后，Ascend 侧有一处必须跟着改：**不能再用"环境变量是否等于 direct"来判断当前是不是 direct 事务**。上游的生效判定是 `reloads_directly(model)`（按模型与配置给出是否走 direct），事务进行中则看模型上的标记 `direct_reload_active(model)`；`direct_reload_enabled()` 只反映环境变量的字面值，在 `auto` 下恒为假。凡是"direct 下才这么做"的分支（例如是否保留源参数、是否安装视图补丁），都要换成前两者。

### 2.2 冷启动：在后处理之前记录布局

冷启动一共四步：加载、记录、后处理、捕获计算图。记录只做一次，之后每轮更新都复用它。三条决定设计形状的要点：

1. **记录必须在后处理之前**。后处理之后的张量已经不是 checkpoint 布局，再记录就记错了参照系。记录的不是"文件里的形状"，而是"本地分片后的可加载形状"——TP 切片、名称映射仍由模型自己的 `load_weights` 负责。
2. **记录挂在张量自己身上**，不挂在模块字典里：张量会被后处理换成新对象，模块字典会失效。
3. **按对象去重、按名字记全**：绑权与共享 embedding 只记一次，但每个名字都要记，因为后处理可能替换掉其中任意一个。

记录的内容是四元组：

| 字段 | 用途 | 少了它会怎样 |
| --- | --- | --- |
| 模型身份 | 区分"本模型记录的"与"别的模型共享来的" | 会把别的模型的更新当成自己的，写坏未发送的数据 |
| shape / stride / dtype / offset | start 时按它重建 checkpoint 视图 | 不知道要恢复成什么布局 |
| 加载器属性 | 后处理可能改切分参数，start 要还原 | 用错的切分参数写入，静默错位 |
| storage 指针 | 判断 storage 是否被搬过 | offset 用错 |

图捕获的是地址，不是参数名、不是 Python 对象，所以"参数看起来换好了"根本不算数。

### 2.3 一轮更新

```mermaid
sequenceDiagram
  autonumber
  participant C as 调用方
  participant W as Worker
  participant X as 输入通道 HCCL/IPC/磁盘
  participant L as 模型 loader
  participant F as finish
  participant P as 后处理
  participant G as 图回放

  C->>W: 暂停推理 排空已有请求
  C->>W: start_weight_update
  W->>W: begin：先做完全部校验 再把参数改指 checkpoint 视图
  loop 每个 bucket
    X->>L: checkpoint 格式的一桶张量
    L->>L: 切片 合并专家索引 原地写入
  end
  C->>W: finish_weight_update
  W->>F: finish_direct_reload
  F->>F: 设备同步 等待跨流写入完成
  F->>F: 清量化方案的一次性标记
  F->>P: 整段重跑后处理
  P->>P: 转回运行布局 写回原有 storage
  P->>P: 派生值原位刷新
  F-->>W: 更新完成
  C->>G: 恢复推理
  G->>G: 读到 B 且地址与捕获时一致
```

读图要点：

- start 之前全部校验完：一旦 start 返回，模型就进入"不能推理"状态，所以可能失败的检查必须提前做完——参数对象是否还在、共享张量的布局有没有被改、storage 是否装得下。
- load 用的是模型自己的 loader，没有"direct 专用 loader"。分片、TP 切片、绑权、专家索引、dtype 转换一份都不重写，这保证更新路径与冷启动路径是同一份代码；代价是调用方必须把每个模块的完整 checkpoint 张量发全。
- finish 是完整重跑而不是增量补几处：后处理本身非幂等（一次量化、一次融合、一次吸收），只有整段重跑才能保证结果等于冷启动。
- 同步点在 finish 开头：接收端可能在别的 stream 上写，不同步就开始后处理会读到半份数据。

### 2.4 保址：后处理不能换地址

后处理天然想"算一个新张量、赋给属性"。direct 要求它写回旧地址，于是上游把常见写法收敛成几个工具。判定只有一条：新张量能不能塞进参数自己那块 storage。

三类会破坏保址的写法：

| 写法 | 典型代码 | 直接后果 |
| --- | --- | --- |
| 新建并赋值 | `layer.weight.data = t.transpose(0, 1).contiguous()` | 换了 storage，图读旧地址，不报错 |
| 删除源参数 | `del layer.w13_weight` | 下一次 start 抛"参数对象被替换" |
| 改名换对象 | `layer.qkv = layer.qkv_proj; del layer.qkv_proj` | 按 checkpoint 名找不到写入目标 |

对应的工具：

| 工具 | 判定 / 动作 |
| --- | --- |
| 保址替换 | 同布局直接原地拷贝；不同布局则判断能否塞进原 storage，能塞就塞回，实在不行才换地址 |
| 原址回填 | 普通属性与 buffer：同 shape/dtype/device 就原地拷贝，否则赋值 |
| 退休 | 打标记：对象与数据都留着（下一轮仍可写入），但被算子参数枚举跳过 |
| 改名共享 | 同一个对象注册成两个名字，共享一块 storage |

"保址"的准确含义不是"从不换地址"，而是**从第一轮开始地址稳定**：冷启动时换一次 storage 完全可以接受，因为图还没捕获；更新期间一旦换了，图就永远读旧地址。

---

## 3. 适配方案

### 3.1 BF16

#### 3.1.1 继承上游

对未量化的 BF16 权重，我们的方案就是**继承上游**：不新增机制代码，直接用上游的 direct reload。原因是这条路径上的加载后处理只做原地变换——布局转换未启用时原样返回入参，MoE 的转置改写落在参数自己的存储上，没有供算子直接读取的派生常量，没有一次性标记，权重经 loader 写入。上游假设的"后处理不会让算子读到的状态跑到参数之外"，在这条路径上成立。

需要单独适配的，只有我们自己实现、并且在加载后处理里做了别的事情的结构，见 3.1.2。除继承之外，BF16 这一轮只做了三件配套工作：启动期把超出支持范围的配置显式拒绝（支持范围是未量化 BF16、Qwen 系、非量化 KV、不开投机解码、不启用融合算子与动态专家部署）；把 direct 纳入仓内 HCCL/IPC 的 e2e 车道；在用户文档里写明用法与边界。

#### 3.1.2 需要适配的结构

继承上游不等于所有结构都能继承。Ascend 的加载后处理在下面几类结构上会把参数变成别的东西——拆成派生参数、切片成常量、重新打包、填充变大。这些都是冷启动的正确做法，但每一条都要额外回答"下一轮怎么办"，上游的默认假设在这些地方不成立。

| 结构 | 谁有 | 后处理产生的状态 | 是否需要适配 |
| --- | --- | --- | --- |
| MLA 吸收 | DeepSeek V4/V4.1、GLM-5.3、Kimi-K3 | 把 `kv_b_proj` 拆成 `W_UK_T`/`W_UV` 两个新参数，并释放源参数 | 需要 |
| 融合预处理 | DeepSeek（未量化的 PROLOG_V3 分支） | 三个供融合算子读的投影张量，加上 dequant scale、quant bias、gamma/beta 等普通属性 | 需要 |
| indexer / KPool 派生常量 | GLM-5.3、DeepSeek V4/V4.1、Kimi-K3.1 | 从权重里切出五个非持久 buffer；切片与 `float()`/`contiguous()` 可能与 checkpoint 参数共享存储 | 需要 |
| 参数化算子布局 | DeepSeek（`wo_a`）、Kimi-K3（conv 打包） | 把二维权重 reshape 成三维、或从 conv 权重打包出算子要的布局 | 需要 |
| 线性注意力填充 | Kimi-K3（padding 由 TP/head 对齐决定）、GLM-5.3（恒为 0） | 运行布局比 checkpoint 布局大，填充区不是 checkpoint 数据 | 视配置（padding 非零时） |
| 普通 MoE 专家 | 全部 MoE 模型 | 转置改写走保址替换，不产生额外状态 | 不需要 |
| 量化 / MTP | 各模型 | 见 3.2、3.3 | 另两块 |

一句话概括这张表：**命中前五类就得单独处理，普通 MoE 可以继承上游，量化与 MTP 转到后两节。**

#### 3.1.3 已适配的结构与可继承范围

从主线代码与实机验证看，这五类都已经落地：MLA 吸收、未量化的融合预处理、KPool 派生常量、`wo_a` 与 Kimi 的 conv 打包都走保址替换；"线性注意力填充"取决于配置——GLM-5.3 的 padding 恒为 0，Kimi 的 padding 由 TP 与 head 的对齐关系决定（`-local_output_size % 16`，FP8_PB_WO 时按 128 对齐），已验证的配置下没有构成额外工作。这两条路径在 Kimi K3.1 与 GLM-5.3-Flash 上实机验证通过。

| 结构 | 当前状态 | 落地方式 |
| --- | --- | --- |
| MLA 吸收 | 已适配（DeepSeek、GLM、Kimi 在用） | 派生参数用保址替换；RL 使能时不再释放作为唯一来源的源参数 |
| 融合预处理（未量化 PROLOG_V3） | 已适配 | 融合投影首次分配、之后原址回填；KV 消费侧保留源投影 |
| indexer / KPool 派生常量 | 已适配（KPool） | 五个 buffer 各自拥有独立 storage，每轮原址回填 |
| 参数化算子布局 | 已适配（`wo_a`、Kimi 的 conv 打包） | reshape / 打包走保址替换 |
| 线性注意力填充 | GLM 恒为 0；Kimi 由配置决定，已验证配置不触发 | 填充区不由 checkpoint 提供，padding 非零时需要清零与全量重发的记账 |
| 普通 MoE 专家 | 继承上游，不需要适配 | 转置改写已经是保址写法 |

由此两条结论可以直接回答"新模型怎么办"：

- 新模型如果命中的都是上面这些已适配项，并且并行、精度、图模式落在已验证范围内，不需要新增适配——直接继承；量化与 MTP 分别见 3.2、3.3，线性注意力填充在 padding 非零时要单独确认。
- 结构相同不等于行为相同。吸收方式（MLA 与 SFA 两套实现）、head 维数、填充对齐、图模式都会改变参数形态，"结构在清单里"只能作为初筛，不能替代一次实机验证。

#### 3.1.4 新模型的判断方法

```mermaid
flowchart TB
  s1["① 看注意力：MLA/SFA 吸收、indexer/KPool、线性注意力"] --> s2["② 看线性层：wo_a、特殊 reshape、量化"]
  s2 --> s3["③ 看 MoE：普通路由专家"]
  s3 --> s4["④ 看 draft/MTP：是否共享 lm_head 或 embedding"]
  s4 --> s5["⑤ 看包装层：多模态、VL、运行期包装"]
  s5 --> d{"对照 3.1.2 的结构清单"}
  d -->|命中已适配项| ok["不需要新增适配：纳入 direct e2e 车道"]
  d -->|命中未适配项| fix["需要适配：保住对象与地址、原址回填、补齐填充记账"]
  d -->|说不清| rej["显式拒绝并写明出路"]
```

第一步看注意力。有没有把 `kv_b_proj` 吸收成 `W_UK_T`/`W_UV`；有没有 indexer 或 KPool；线性注意力是什么实现——带 conv 打包与输出填充的处理方式与 GDN 这类没有加载后处理的完全不同。

第二步看线性层。有没有 `wo_a` 这类需要 reshape 的投影；有没有"先转 fp32 再转运行布局"的特例；有没有量化（有就转入 3.2）。

第三步看 MoE。RL 场景下是普通路由专家，这一项天然成立；一旦启用动态专家部署或融合算子，专家会被拆成列表，那是另一条路，不在本轮范围。

第四步看 draft/MTP。有没有共享词表投影、共享 embedding；有就转入 3.3，先定语义再谈适配。

第五步看包装层。多模态与 VL 模型会包一层 `language_model`，包装层如果自己也转发一次后处理，就会与上游的子模块优先遍历重叠，同一个后处理跑两遍以上——这不会报错，只会让执行次数与预期不一致。

判定时可以直接用下面的自查表，任何一项答"是"就展开检查：

| # | 问题 | 对应结构 |
| --- | --- | --- |
| 1 | 后处理是否新建了参数，或删除、改名了源参数 | MLA 吸收 |
| 2 | 后处理是否把权重切成几段拼成新张量给融合算子用 | 融合预处理 |
| 3 | 后处理是否从参数里切片、`float()`、`contiguous()` 出 buffer | indexer / KPool |
| 4 | 后处理是否 reshape、重打包，让算子按新布局读 | 参数化算子布局 |
| 5 | 运行布局是否比 checkpoint 布局大（填充、对齐） | 线性注意力填充 |
| 6 | 是否存在"只做一次"的标记或转换缓存 | 量化 |
| 7 | 是否有权重绕过 loader 直接写进 `param.data` | 写路径 |
| 8 | draft 与 target 是否共享存储 | 投机解码 |

工具上只需要两条命令拿到候选清单：`grep -n "def process_weights_after_loading"` 得到全部后处理点；`grep -n "replace_parameter\|refill_\|dispose_layer"` 看出哪些地方已经做了保址处理。剩下的工作是对每个后处理点看它调用的 helper——转换往往藏在 helper 里而不在函数体内。

最后落结论只有三档：能直接跑、需要改代码、说不清。**说不清时不要让它静默走 direct**，这是这一轮最重要的一条纪律。

### 3.2 低精（量化）

量化与 BF16 的差别不只是权重变成低精度：权重旁边多了一份分组 scale，量化方案自己还有一套转换流程。下表以训练侧预量化、推理侧接收 ModelSlim checkpoint 格式为例；设原始 Linear 权重为 `[N,K]`，沿输入维 K 每 32 个值一组，示例中 K 为 32 的整数倍。

| 格式 | 发送的权重 | 发送的 weight_scale |
| --- | --- | --- |
| BF16 | `[N,K]`，每个值 2 字节 | 无 |
| W8A8_MXFP8 | `[N,K]`，每个 E4M3 值 1 字节 | `[N,K/32]`，每组 1 个 E8M0 字节 |
| W4A8_MXFP | `[N,K/2]`，每字节打包 2 个 E2M1 值 | `[N,K/32]`，每组 1 个 E8M0 字节 |

1. **按配方生成一轮完整的更新。** 用 `quant_model_description.json` 将 checkpoint 名称对应到量化方案。量化投影每轮提供同版本的 weight 和 scale，标为 `FLOAT` 的层按原精度加载。发送元数据使用打包后的 dtype 和 shape。
2. **让融合和分片同时覆盖 scale。** 查 QKV、gate/up、MoE 的 `w13` 和 `w2` 是否把权重及其 scale 放到了同一 rank、同一专家。沿 K 切时，FP4 的权重偏移按打包字节计算，scale 偏移按组计算。例如 MXFP4 MoE 的 down projection 在 K=2304、TP=8 时，每 rank 有 288 个值和 9 组 scale。该算子成对读取 scale，所以运行时补成 10 组，checkpoint 仍是 9 组。
3. **每轮重做 NPU 算子需要的后处理。** 逐层确认权重转置、scale 重排、padding 及必要的 NZ 转换都能再次执行。Ascend 的 MXFP 方法曾因冷启动留下私有"已转换"标记，导致第二轮跳过转换。PR #22941 将相关 Linear/MoE 方法接入上游每轮会清理的 `_already_called_process_weights_after_loading` 标记。需要确认各个模型是否有单独的标记用于处理推理布局重排的问题。
4. **检查图实际读取的权重和 scale。** 标准 Linear/MoE 已覆盖的布局可以复用。若新模型有专用投影或融合 attention，要追到算子入参。例如 DeepSeek V4 的 `wo_a` 每轮需把二维 checkpoint 重建成三维 grouped 权重和对应 scale。Kimi 的 fused MLA 则要原位刷新三份投影权重和三份 scale；重新绑定属性会让已捕获图继续读旧地址，首 token 可能正常，后续 decode 开始偏离。

#### BF16 与 MXFP 主模型的在线换权调用栈

以 HCCL 发送 checkpoint 权重为例。两条路径都已在冷启动时记录 checkpoint 布局，并在暂停生成后进入下图。设置 `VLLM_RELOAD_MODE=direct` 时，上游 `lifecycle.py` 的 `start_reload` 和 `finish_reload` 分别调用 direct 的开始和结束函数。两种精度共用这两个调用点，图中的分支标出输入和层后处理的差异。

```mermaid
sequenceDiagram
    participant Trainer as 训练侧
    participant Worker as NPUWorker
    participant Engine as HCCL 接收引擎
    participant Reload as 上游 reload
    participant Model as 主模型及其层

    Trainer->>Worker: start_weight_update()
    Worker->>Engine: start_weight_update()
    Engine->>Reload: start_reload(target)
    Reload->>Reload: begin_direct_reload(target)
    loop 每一批 checkpoint 张量
        Trainer->>Worker: update_weights(update_info)
        Worker->>Engine: update_weights → receive_weights
        alt 普通 BF16
            Engine->>Model: load_weights 加载 BF16 权重
        else 训练侧预量化 MXFP
            Engine->>Model: load_weights 加载量化权重、scale 及 FLOAT 项
            Model->>Model: weight_loader 按分组和专家映射写入分片
        end
    end
    Trainer->>Worker: finish_weight_update()
    Worker->>Engine: finish_weight_update()
    Engine->>Reload: finish_reload(target, config, device)
    Reload->>Reload: finish_direct_reload(target, config, device)
    Reload->>Model: process_weights_after_loading
    alt 普通 BF16
        Model->>Model: 执行该层的 BF16 后处理（如有）
    else MXFP
        Model->>Model: 重排 weight 和 scale，回填算子持有的缓冲区
    end
```

HCCL 接收引擎继承上游引擎的 start/finish。中间每批由 Ascend 的 `receive_weights` 接收广播数据，再交给 `model.load_weights`。MXFP 的布局重排发生在最后的层后处理，`finish_direct_reload` 会先同步设备写入并清除量化层的一次性处理标记。[Ascend HCCL 接收实现](https://github.com/vllm-project/vllm-ascend/blob/8c990b602b257a02f7e0c338619d615f44c12601/vllm_ascend/distributed/weight_transfer/hccl_engine.py) · [上游模式分派](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/model_executor/model_loader/reload/lifecycle.py) · [direct 后处理](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/model_executor/model_loader/reload/direct.py#L238-L260)

### 3.3 投机解码（MTP / draft）

投机解码要更新两个模型对象：target 与 draft。它们各自记录 checkpoint 布局、各自有一份参数，同时又共享一部分权重。下表是对应的适配工作，以及新模型要检查的实现。

| 适配工作 | 新模型要检查的实现 |
| --- | --- |
| 选中真正执行推测解码的 draft | `get_draft_model()` 应返回 speculator 使用的模型，并能取到它自己的 `draft_model_config`。流式更新用 `start_draft_weight_update()` 开始，复用 `update_weights()` 和 `finish_weight_update()`。target 与 draft 使用独立、不重叠的会话，结束后恢复默认 target。 |
| 划清参数所有权 | 即使共用 checkpoint 目录，也要区分 draft 私有参数和 target 共享参数。例如 DeepSeek V4 MTP 的 `mtp.0.e_proj.weight`、`h_proj.weight` 属于 draft。实际共享的 embedding、lm_head 可由 target 更新；草稿自有输出头则须完整加载。共享关系需在热更新后继续指向同一存储。 |
| 刷新草稿推理的派生状态 | 沿 `propose()` 检查它读取的参数、普通 Tensor 和共享引用。Qwen3 DFlash 会读取 `_fused_kv_weight`、`_k_norm_weights` 等派生张量，更新时要刷新内容并保留图地址。DeepSeek V4 DSpark 曾重复注册 `hc_head_fn/base/scale`，需要明确唯一的加载归属。由 target 派生的副本还要在 **target-only 更新**后刷新。 |

**磁盘 reload 也要确认更新对象。** GLM-5.3-Flash MTP 曾出现 target 已切到 B、draft 仍在 A，而生成 token 能与 B 对上的情况。开放 PR #24325 在 Ascend MRV2 的磁盘入口增加 `draft_weights_path`，让 draft 使用自己的加载配置和上下文。该 PR 的早期版本在缩层 BF16 模型、A5、TP2/EP2 上跑过 direct，评审修改后的版本仍待真机复验。

**若草稿也用 MXFP**，还要把 3.2 的检查落实到 draft 的私有层。例如 DeepSeek V4.1 DSpark 的 `main_proj` 曾按 BF16 构造，checkpoint 带来的 scale 无处加载。修复使用 draft 对应的量化配置，并用 `mtp.0.main_proj` 前缀匹配配方。该案例说明了冷加载入口的适配，热更新还需对这层的 weight、scale 和实际 proposal 做验证。

#### 普通 BF16 主模型与投机解码草稿的在线换权调用栈

两条分支各代表一次独立的 HCCL 更新。图中 `model` 表示本轮接收权重的对象。普通 BF16 会话默认指向 target，草稿会话在调用 `start_reload` **之前**切换到 draft 及其配置。图中画的是显式启用 direct 后需要验证的调用路径，现有草稿 HCCL 回归的默认模式见 3.4。

```mermaid
sequenceDiagram
    participant Trainer as 训练侧
    participant Worker as NPUWorker
    participant Engine as HCCL 接收引擎
    participant Reload as 上游 reload
    participant Model as 本轮模型及其层

    alt 普通 BF16 主模型
        Trainer->>Worker: start_weight_update()
        Worker->>Worker: _start_weight_update()，默认 model 为 target
    else 投机解码，只更新 BF16 草稿
        Trainer->>Worker: start_draft_weight_update()
        Worker->>Worker: _start_weight_update(is_draft=True)
        Worker->>Worker: get_draft_model() 取得运行中的 draft
        Worker->>Engine: set_weight_update_target(draft, draft_config)
    end
    Worker->>Engine: start_weight_update()
    Engine->>Reload: start_reload(model)
    Reload->>Reload: begin_direct_reload(model)
    loop 每一批属于本轮模型的权重
        Trainer->>Worker: update_weights(update_info)
        Worker->>Engine: update_weights → receive_weights
        Engine->>Model: model.load_weights(weights)
    end
    Trainer->>Worker: finish_weight_update()
    Worker->>Engine: finish_weight_update()
    Engine->>Reload: finish_reload(model, model_config, device)
    Reload->>Reload: finish_direct_reload(model, model_config, device)
    Reload->>Model: process_weights_after_loading
    Worker->>Engine: reset_weight_update_target()，恢复默认 target
```

因此，草稿会话实际调用的是 `begin_direct_reload(draft)` 和 `finish_direct_reload(draft, draft_config, device)`。如果投机服务本轮只换 **target**，则走图中主模型分支；成功结束后，worker 还会调用 `model_runner.on_target_weights_replaced()`，供 runner 刷新依赖 target 的草稿状态。验证草稿分支时，应在恢复生成后观察 `propose()` 的候选 token。[上游 worker 会话路由](https://github.com/vllm-project/vllm/blob/c410543d9ffff03f5f6c4a8c0ae1d3ad082c4a15/vllm/v1/worker/gpu_worker.py) · [Ascend 草稿更新与 proposal 验收](https://github.com/vllm-project/vllm-ascend/pull/20205)

### 3.4 新模型的验收

| 验收对象 | 测试设计 | 判据 |
| --- | --- | --- |
| MXFP 主模型 | 独立冷加载同格式的 A、B，再让同一服务执行 A → B → A。选择会同时改变 weight 和 scale 的 B。 | 每轮多 token 输出和 logprobs 对齐对应冷加载；各 rank 代表性 weight/scale 随版本变化并恢复；图模式下实际 replay、原地址稳定、零重捕。另用 BF16 冷加载衡量量化精度损失。[本项目全层验证报告](./test-results/math500-12runs-20261127-c128/Math500精度验证报告.md) |
| BF16 草稿 | 从 `(T0,D0)` 依次只换 D1、只换 T1、只换 D2。每轮分别冷加载 `(T0,D1)`、`(T1,D1)`、`(T1,D2)` 作参考。 | 同时比较 target 验证前的 draft proposal、最终 token/logprobs、双方私有权重、共享地址和派生张量；在各自启用图的路径检查真实回放。[Ascend 交替换权测试](https://github.com/vllm-project/vllm-ascend/blob/8c990b602b257a02f7e0c338619d615f44c12601/tests/e2e/common/rlhf/weight_transfer/hccl.py#L315-L356) |

Ascend 已合入 MTP、EAGLE3、DFlash、DSpark 的 HCCL 草稿换权。官方文档列出 PP=1、`weight_nz_mode=0`，NPU IPC 草稿换权标为未验证。核对到的草稿 HCCL 回归默认显式使用 `layerwise`。新模型要声明支持 direct，需显式运行 `VLLM_RELOAD_MODE=direct`，确认该轮实际进入 direct 的 begin/finish，并完成上表对应的冷加载对照。[Ascend 官方支持范围](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/rl.html#speculative-draft-weight-updates) · [草稿测试的 reload 模式](https://github.com/vllm-project/vllm-ascend/blob/8c990b602b257a02f7e0c338619d615f44c12601/tests/e2e/common/rlhf/weight_transfer/hccl.py#L224-L253)

---

## 4. 收益

### 4.1 功能收益

| 收益 | 口径 | 结果 |
| --- | --- | --- |
| 不重建层、不重捕图 | 更新后沿用更新前的 decode 图 | 图实例不变、捕获数不增、回放数递增 |
| 数值等价于冷启动 | 独立冷 A / 冷 B 为参考，热模型 A→A→B→A | 逐轮 token 一致；top-5 logprob 绝对误差 ≤ 1e-4 |
| 三个更新入口可用 | HCCL / NPU IPC / 磁盘 checkpoint | 同一 baseline 上三个入口功能验收通过，更新前后双接口 text/token/logprob 完全一致 |
| 多轮无残留 | 更新后已分配显存与更新前对比 | 两种机制均为 Δ = 0（不增长、不泄漏） |

### 4.2 显存收益

测量条件（一次完整对照，两组除机制外完全一致）：

| 项 | 配置 |
| --- | --- |
| 模型 | Qwen3.5-35B-A3B（MoE，256 专家 top-8；真实全层 66.97 GiB / 35.95B 参数） |
| 硬件 | 单机 8 卡（A3），单卡 64 GiB HBM |
| 并行 | TP=4 × DP=2 + EP=8，`max_model_len=65536`，`gpu-memory-utilization=0.85` |
| 执行模式 | 图模式（`FULL_AND_PIECEWISE` + npugraph_ex），capture sizes `[1,2,4,8,16]` |
| 更新入口 | 磁盘 checkpoint（14 分片 / 1811 张量 / 71.9 GB） |
| 对齐手段 | 两组统一 `--num-gpu-blocks-override 6500`（KV 块数对齐）、各自独立编译缓存、同一份 checkpoint 与 prompt |

结果（8 worker，每 worker 独立采样）：

| 指标 | layerwise | direct | 差值（layerwise − direct） |
| --- | --- | --- | --- |
| 更新前已分配（单 worker） | 49 894.6 MiB | 49 894.6 MiB | 0 |
| 更新后已分配（单 worker） | 49 894.6 MiB（Δ 0） | 49 894.6 MiB（Δ 0） | 0 |
| 更新期间临时增量（单 worker） | 384.0 MiB | 192.0 MiB | −192.0 MiB（少 50%） |
| 更新期间临时增量（8 worker 合计） | 3 072.0 MiB | 1 536.0 MiB | −1 536.0 MiB（−1.5 GiB） |
| 单 worker 峰值已分配 | 50 276.9 MiB | 50 084.9 MiB | −192.0 MiB |
| 单设备 HBM 峰值 | 12 662.6 MiB | 12 417.4 MiB | −245.2 MiB |

三条结论：两种机制更新后常驻显存都不增长（`restored_delta` 为 0），这是 direct 能在共卡场景长期跑的前提；direct 的更新期间临时增量是 layerwise 的一半，单 worker 峰值同步低 192 MiB；设备级 HBM 峰值（每 200 ms 采样，含非分配器内存与碎片）direct 比 layerwise 低 245 MiB，与分配器口径方向一致。
