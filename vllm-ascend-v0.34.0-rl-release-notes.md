## v0.34.0 — 强化学习（RL）

### 新特性

- **Sparse HCCL** 强化学习权重更新场景新增 `sparse_hccl` 后端，适用于强化学习中每轮仅更新少量权重的场景。训练端只传输变更位置的索引和新值，推理端据此原地更新对应权重，减少通信量。两端需从同一检查点启动，当前仅支持未量化的 ND 格式权重。 [#18915](https://github.com/vllm-project/vllm-ascend/pull/18915)
- **Direct Weight Reload** 设置 `VLLM_RELOAD_MODE=direct` 后，更新权重时采用原地重载，无需逐层重建临时参数，可节省显存并复用已捕获的解码图。暂不支持与 Fused MC2 或 MegaMoE 同时使用。 [RFC #22836](https://github.com/vllm-project/vllm-ascend/issues/22836) [#22493](https://github.com/vllm-project/vllm-ascend/pull/22493) [#26380](https://github.com/vllm-project/vllm-ascend/pull/26380)
- **草稿模型权重更新** 支持通过 HCCL 单独更新 MTP、EAGLE3、DFlash 和 DSpark 草稿模型的权重。已支持 Kimi-K3、Kimi-K3.1、Step5、Qwen3.5-35B 和 Qwen3.8-Flash-Next 模型的草稿模型权重更新。 [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205)
- **Weight Checker** 提供跨模型通用的 `POST /weight_checker` 接口，可按 rank 计算参数校验和、重置权重，并在重新加载后与基准值比对，排查权重漏更新问题。 [#18500](https://github.com/vllm-project/vllm-ascend/pull/18500)
- **Trace Replay** 支持在 Model Runner V2 中通过 `--enable-trace-replay` 开启解码轨迹回放。模型按 `trace_decode_token_ids` 指定的序列解码，并返回各 token 在原始模型分布下的对数概率。 [#15604](https://github.com/vllm-project/vllm-ascend/pull/15604)

### 稳定性与问题修复

- **逐层权重更新（Layerwise）** 修复了多款模型在权重重载后仍使用旧参数的问题。 [问题跟踪 #22140](https://github.com/vllm-project/vllm-ascend/issues/22140)
  - **HCCL** 复用上游传输流程 [#18944](https://github.com/vllm-project/vllm-ascend/pull/18944)，统一 Worker 初始化逻辑 [#22447](https://github.com/vllm-project/vllm-ascend/pull/22447)。修复了混合数据类型张量解包时的内存对齐问题 [#19164](https://github.com/vllm-project/vllm-ascend/pull/19164)，并规范了分块接收和加载的执行顺序 [#20676](https://github.com/vllm-project/vllm-ascend/pull/20676)。
  - **NPU IPC** 修复了分块传输时重复加载权重的问题 [#16959](https://github.com/vllm-project/vllm-ascend/pull/16959)，按实际分配的 NPU 选择 IPC 句柄 [#18848](https://github.com/vllm-project/vllm-ascend/pull/18848)，并解决了多轮更新后的共享缓冲区泄漏 [#20740](https://github.com/vllm-project/vllm-ascend/pull/20740)。
  - **权重加载** 修复了填充行被误识别为权重分片 [#24904](https://github.com/vllm-project/vllm-ascend/pull/24904)、SFA 原始权重被提前释放 [#16700](https://github.com/vllm-project/vllm-ascend/pull/16700) 和 Attention Sink 参数更新未生效 [#16958](https://github.com/vllm-project/vllm-ascend/pull/16958) 的问题。
  - **图回放** 修复了重载后仍使用旧的 FP32 权重 [#15666](https://github.com/vllm-project/vllm-ascend/pull/15666)、MLA/SFA 派生权重 [#16717](https://github.com/vllm-project/vllm-ascend/pull/16717)、KDA 卷积和 KPool 投影缓存 [#19828](https://github.com/vllm-project/vllm-ascend/pull/19828)，以及门控残差层参数 [#26380](https://github.com/vllm-project/vllm-ascend/pull/26380) 的问题。
  - **多模态推理** 修复了权重更新后仍使用旧图像标记参数的问题。 [#19328](https://github.com/vllm-project/vllm-ascend/pull/19328)
- **睡眠模式（Sleep Level 2）** 修复了唤醒后部分 RoPE 缓存和 SFA 索引张量未恢复 [#16725](https://github.com/vllm-project/vllm-ascend/pull/16725)，以及 Engram 的 UVA 地址表丢失 [#18491](https://github.com/vllm-project/vllm-ascend/pull/18491) 的问题。 [RFC #16558](https://github.com/vllm-project/vllm-ascend/issues/16558)
- **采样掩码（Sampling Mask）** 修复了投机解码单轮输出多个 token 时，回放的采样掩码与 token 错位的问题。 [#19866](https://github.com/vllm-project/vllm-ascend/pull/19866)
- **批次不变性（Batch Invariance）** [RFC #5487](https://github.com/vllm-project/vllm-ascend/issues/5487)
  - 修正了 NPU 确定性级别设置，使支持批次不变性的算子按预期执行。 [#21527](https://github.com/vllm-project/vllm-ascend/pull/21527)
  - 修复了 FIA 工作区大小计算错误导致图捕获失败的问题。 [#21176](https://github.com/vllm-project/vllm-ascend/pull/21176)
  - 修复了 Qwen3.5-35B-A3B 因 GDN 后端未声明支持批次不变性而无法启动的问题。 [#19442](https://github.com/vllm-project/vllm-ascend/pull/19442)
- **对数概率（logprobs）** 对齐了所选 token 的并列排名规则 [#20109](https://github.com/vllm-project/vllm-ascend/pull/20109)，修复了 Model Runner V2 未按 `logprob_token_ids` 返回指定 token 分数 [#20434](https://github.com/vllm-project/vllm-ascend/pull/20434)，以及大词表下填充候选 token 时可能越界访问内存 [#26418](https://github.com/vllm-project/vllm-ascend/pull/26418) 的问题。

### 已知问题

#### 特性相关问题

- **Direct Reload 功能** v0.34.0 暂不支持 DeepSeek-V4、DeepSeek-V4.1（含 DeepSeek-V4.1-Flash）和 DeepSeek-V4-Flash-Vision 模型。主线已支持这些模型。 [#23156](https://github.com/vllm-project/vllm-ascend/pull/23156)
- **Layerwise Reload 功能** v0.34.0 暂不支持 Kimi-K3 和 Kimi-K3.1。相关修复见反合 PR [#26526](https://github.com/vllm-project/vllm-ascend/pull/26526)。
- **低精度权重更新** v0.34.0 暂不支持全量低精度权重更新，相关进展见 [RFC #28096](https://github.com/vllm-project/vllm-ascend/issues/28096)。建议上游用户参考 vLLM Ascend 的 RFC 方案，在 RL 框架内应用相应补丁。
- **批次不变性** v0.34.0 中，`batch_invariant_ops` 算子包与 PyTorch 2.13 的兼容性问题尚未修复，暂不支持批次不变性。反合 PR [#28225](https://github.com/vllm-project/vllm-ascend/pull/28225) 合入后即可支持。

#### 模型特殊问题

- **DeepSeek-V4.1（含 DeepSeek-V4.1-Flash）** 以下 Engram 问题在 v0.34.0 中仍然存在，主线已修复。
  - 启用 CPU 卸载后，在线更新时可能忽略传入的新权重，仍从启动检查点读取 Engram 表。 [#22162](https://github.com/vllm-project/vllm-ascend/pull/22162)
  - Model Runner V2 启用 CPU 卸载后，只要 `DP > 1` 或 `PCP > 1`，即使设置了 `dp_shared_memory=false`，推理进程仍会开启共享。主线会在启动时拒绝该配置。 [#24129](https://github.com/vllm-project/vllm-ascend/pull/24129)
  - 启用 Engram 卸载并指定 `--load-format dummy` 时，模型可能启动失败。 [#23870](https://github.com/vllm-project/vllm-ascend/pull/23870)
  - 初始化共享 UVA 时，如果集合通信失败，主机共享内存和 CANN 注册资源可能未完全释放。 [#24420](https://github.com/vllm-project/vllm-ascend/pull/24420)
