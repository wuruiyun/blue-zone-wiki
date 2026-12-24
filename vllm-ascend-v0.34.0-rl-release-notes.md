## v0.34.0 — 强化学习（RL）

### 新特性

- **Sparse HCCL** 新增与模型架构无关的 `sparse_hccl` 后端。训练端和推理端从同一检查点启动后，只需传输变更位置的索引和新值，即可在推理端原地更新未量化的 ND 格式权重。 [#18915](https://github.com/vllm-project/vllm-ascend/pull/18915)
- **Direct Weight Reload** 设置 `VLLM_RELOAD_MODE=direct` 后，更新权重时采用原地重载，无需逐层重建临时参数，可节省显存并复用已捕获的解码图。暂不支持与 Fused MC2 或 MegaMoE 同时使用。 [RFC #22836](https://github.com/vllm-project/vllm-ascend/issues/22836) [#22493](https://github.com/vllm-project/vllm-ascend/pull/22493)
- **草稿模型权重更新** 支持通过 HCCL 单独更新 MTP、EAGLE3、DFlash 和 DSpark 草稿模型的权重。GLM-5.3-Flash 暂不支持此功能。 [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205)
- **Weight Checker** 提供跨模型通用的 `POST /weight_checker` 接口，可按 rank 计算参数校验和、重置权重，并在重新加载后与基准值比对，排查权重漏更新问题。 [#18500](https://github.com/vllm-project/vllm-ascend/pull/18500)
- **Trace Replay** 支持在 Model Runner V2 中通过 `--enable-trace-replay` 开启解码轨迹回放。模型按 `trace_decode_token_ids` 指定的序列解码，并返回各 token 在原始模型分布下的对数概率。 [#15604](https://github.com/vllm-project/vllm-ascend/pull/15604)

### 稳定性与问题修复

- **逐层权重更新（Layerwise）** 修复了部分模型在逐层更新时权重分片加载错误、Attention Sink 参数更新未生效、派生权重未刷新及图回放仍读取旧权重的问题。 [问题跟踪 #22140](https://github.com/vllm-project/vllm-ascend/issues/22140) [#24904](https://github.com/vllm-project/vllm-ascend/pull/24904) [#26380](https://github.com/vllm-project/vllm-ascend/pull/26380) [#16700](https://github.com/vllm-project/vllm-ascend/pull/16700) [#16717](https://github.com/vllm-project/vllm-ascend/pull/16717) [#19828](https://github.com/vllm-project/vllm-ascend/pull/19828) [#15666](https://github.com/vllm-project/vllm-ascend/pull/15666) [#16958](https://github.com/vllm-project/vllm-ascend/pull/16958) [#18491](https://github.com/vllm-project/vllm-ascend/pull/18491) [#19328](https://github.com/vllm-project/vllm-ascend/pull/19328)
  - **HCCL** 修复了打包传输时混合数据类型张量的内存对齐问题，并确保各分块接收完成后再解包和加载。 [#18944](https://github.com/vllm-project/vllm-ascend/pull/18944) [#20676](https://github.com/vllm-project/vllm-ascend/pull/20676) [#19164](https://github.com/vllm-project/vllm-ascend/pull/19164) [#22447](https://github.com/vllm-project/vllm-ascend/pull/22447)
  - **NPU IPC** 修复了更新结束后部分权重未生效、分块传输时重复加载权重，以及多轮更新后共享缓冲区泄漏的问题。 [#16959](https://github.com/vllm-project/vllm-ascend/pull/16959) [#18848](https://github.com/vllm-project/vllm-ascend/pull/18848) [#20740](https://github.com/vllm-project/vllm-ascend/pull/20740)
- **睡眠模式（Sleep Level 2）** 修复了唤醒后因部分 RoPE 缓存和 SFA 索引张量未恢复而导致的推理结果异常。 [RFC #16558](https://github.com/vllm-project/vllm-ascend/issues/16558) [#16725](https://github.com/vllm-project/vllm-ascend/pull/16725)
- **采样掩码（Sampling Mask）** 修复了投机解码回放时的掩码错位问题。单轮输出多个 token 时，每个 token 现在使用对应 logits 行的采样掩码。 [#19866](https://github.com/vllm-project/vllm-ascend/pull/19866)
- **批次不变性（Batch Invariance）** 修正了 NPU 确定性级别设置和 FIA 工作区大小计算，解决了图捕获失败的问题。修复了 Qwen3.5-35B-A3B 因 GDN 后端未声明支持批次不变性而无法启动的问题。 [RFC #5487](https://github.com/vllm-project/vllm-ascend/issues/5487) [#21527](https://github.com/vllm-project/vllm-ascend/pull/21527) [#21176](https://github.com/vllm-project/vllm-ascend/pull/21176) [#19442](https://github.com/vllm-project/vllm-ascend/pull/19442)
- **对数概率（logprobs）** 所选 token 的并列排名规则与上游 vLLM 保持一致。修复了 Model Runner V2 未按 `logprob_token_ids` 返回指定 token 分数，以及大词表下填充候选 token 时可能越界访问内存的问题。 [#20109](https://github.com/vllm-project/vllm-ascend/pull/20109) [#20434](https://github.com/vllm-project/vllm-ascend/pull/20434) [#26418](https://github.com/vllm-project/vllm-ascend/pull/26418)

### 已知问题

- **DeepSeek-V4、DeepSeek-V4.1（含 DeepSeek-V4.1-Flash）和 DeepSeek-V4-Flash-Vision** 使用 Direct Reload 更新权重后，图回放可能仍读取旧权重。DeepSeek-V4.1 启用 Engram CPU 卸载时，在线更新可能未写入新的表数据，使用 `--load-format dummy` 启动也可能失败。若共享 UVA 初始化期间的集合通信失败，共享内存和 CANN 注册资源可能未完全释放。 [#27300](https://github.com/vllm-project/vllm-ascend/pull/27300) [#26527](https://github.com/vllm-project/vllm-ascend/pull/26527) [#23870](https://github.com/vllm-project/vllm-ascend/pull/23870) [#24420](https://github.com/vllm-project/vllm-ascend/pull/24420)
- **Kimi-K3 和 Kimi-K3.1** 从 Level 2 唤醒或通过 NPU IPC、HCCL 逐层更新权重后，部分运行时状态可能未正确恢复，导致推理结果异常。 [#22140](https://github.com/vllm-project/vllm-ascend/issues/22140)
- **低精度权重更新** 在昇腾 950（A5）上，部分模型更新 ModelSlim `W8A8_MXFP8` 权重后，图回放可能仍读取旧的投影权重或量化缩放因子。`W4A8_MXFP4` 权重更新可能因 ND 与 NZ 布局不匹配而失败。 [RFC #28096](https://github.com/vllm-project/vllm-ascend/issues/28096)
- **批次不变性** A3 和 A5 上 `batch_invariant_ops` 算子包与 PyTorch 2.13 的兼容性问题仍未修复，无法启用批次不变性。
