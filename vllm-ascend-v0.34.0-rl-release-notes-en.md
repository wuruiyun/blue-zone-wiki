# Release Notes

## v0.34.0

This section covers reinforcement learning (RL) in vLLM Ascend v0.34.0.

### Features

- **Sparse HCCL** — The new `sparse_hccl` backend supports RL workloads where only a small fraction of weights change in each training iteration. To reduce communication overhead, the trainer sends only the indices and new values of the changed weights. Inference workers apply the updates in place. Both sides must start from the same checkpoint. Only unquantized weights in ND format are currently supported. [#18915](https://github.com/vllm-project/vllm-ascend/pull/18915)
- **Direct Weight Reload** — Set `VLLM_RELOAD_MODE=direct` to reload weights in place without recreating temporary parameters for each layer. This reduces device memory usage and allows the model to reuse captured decode graphs. Direct reload cannot currently be used with Fused MC2 or MegaMoE. [RFC #22836](https://github.com/vllm-project/vllm-ascend/issues/22836) [#22493](https://github.com/vllm-project/vllm-ascend/pull/22493) [#26380](https://github.com/vllm-project/vllm-ascend/pull/26380)
- **Draft Model Weight Updates** — HCCL now supports updating the weights of MTP, EAGLE3, DFlash, and DSpark draft models independently of the target model. Draft model weight updates are available for Kimi-K3, Kimi-K3.1, Step5, Qwen3.5-35B, and Qwen3.8-Flash-Next. [#20205](https://github.com/vllm-project/vllm-ascend/pull/20205)
- **Weight Checker** — The new `POST /weight_checker` endpoint works across models. It can compute parameter checksums for each rank, reset weights, and compare checksums against a baseline after a reload to identify missed updates. [#18500](https://github.com/vllm-project/vllm-ascend/pull/18500)
- **Trace Replay** — Use `--enable-trace-replay` to enable decoding trace replay in Model Runner V2. The model decodes the sequence specified by `trace_decode_token_ids` and returns the log probability of each token under the original model distribution. [#15604](https://github.com/vllm-project/vllm-ascend/pull/15604)

### Stability and Bug Fixes

- **Layerwise Weight Updates** — Fixed an issue that caused several models to keep using stale parameters after a weight reload. [Tracking issue #22140](https://github.com/vllm-project/vllm-ascend/issues/22140)
  - **HCCL** — Reused the upstream weight transfer workflow [#18944](https://github.com/vllm-project/vllm-ascend/pull/18944) and unified worker initialization [#22447](https://github.com/vllm-project/vllm-ascend/pull/22447). Fixed a memory alignment issue when unpacking tensors of different data types [#19164](https://github.com/vllm-project/vllm-ascend/pull/19164) and standardized the order in which workers receive and load weight chunks [#20676](https://github.com/vllm-project/vllm-ascend/pull/20676).
  - **NPU IPC** — Fixed duplicate weight loading during chunked transfers [#16959](https://github.com/vllm-project/vllm-ascend/pull/16959). Workers now select IPC handles based on their assigned NPU [#18848](https://github.com/vllm-project/vllm-ascend/pull/18848). Fixed a shared buffer leak after repeated updates [#20740](https://github.com/vllm-project/vllm-ascend/pull/20740).
  - **Weight Loading** — Fixed issues that caused the loader to mistake padding rows for weight shards [#24904](https://github.com/vllm-project/vllm-ascend/pull/24904), release the original SFA weights too early [#16700](https://github.com/vllm-project/vllm-ascend/pull/16700), or fail to apply updates to Attention Sink parameters [#16958](https://github.com/vllm-project/vllm-ascend/pull/16958).
  - **Graph Replay** — Fixed cases where graph replay continued to use stale FP32 weights [#15666](https://github.com/vllm-project/vllm-ascend/pull/15666), derived MLA/SFA weights [#16717](https://github.com/vllm-project/vllm-ascend/pull/16717), KDA convolution and KPool projection caches [#19828](https://github.com/vllm-project/vllm-ascend/pull/19828), or gated residual layer parameters [#26380](https://github.com/vllm-project/vllm-ascend/pull/26380) after a reload.
  - **Multimodal Inference** — Fixed an issue that caused inference to use stale image token parameters after a weight update. [#19328](https://github.com/vllm-project/vllm-ascend/pull/19328)
- **Sleep Mode (Level 2)** — Fixed issues that prevented some RoPE caches and SFA index tensors [#16725](https://github.com/vllm-project/vllm-ascend/pull/16725) and the Engram UVA address table [#18491](https://github.com/vllm-project/vllm-ascend/pull/18491) from being restored on wake-up. [RFC #16558](https://github.com/vllm-project/vllm-ascend/issues/16558)
- **Sampling Mask** — Fixed a misalignment between replayed sampling masks and output tokens when speculative decoding produced multiple tokens in a single step. [#19866](https://github.com/vllm-project/vllm-ascend/pull/19866)
- **Batch Invariance** [RFC #5487](https://github.com/vllm-project/vllm-ascend/issues/5487)
  - Corrected the NPU determinism level so that operators supporting batch invariance run as expected. [#21527](https://github.com/vllm-project/vllm-ascend/pull/21527)
  - Fixed an incorrect FIA workspace size calculation that caused graph capture to fail. [#21176](https://github.com/vllm-project/vllm-ascend/pull/21176)
  - Fixed a startup failure in Qwen3.5-35B-A3B that occurred because the GDN backend did not declare support for batch invariance. [#19442](https://github.com/vllm-project/vllm-ascend/pull/19442)
- **Log Probabilities (logprobs)** — Standardized the handling of ties when ranking selected tokens [#20109](https://github.com/vllm-project/vllm-ascend/pull/20109). Fixed an issue where Model Runner V2 failed to return scores for the tokens specified by `logprob_token_ids` [#20434](https://github.com/vllm-project/vllm-ascend/pull/20434) and a potential out-of-bounds memory access when padding candidate tokens for large vocabularies [#26418](https://github.com/vllm-project/vllm-ascend/pull/26418).

### Known Issues

#### Feature-Specific Issues

- **Direct Reload** — In v0.34.0, DeepSeek-V4, DeepSeek-V4.1 (including DeepSeek-V4.1-Flash), and DeepSeek-V4-Flash-Vision do not support direct reload. Support has since been added on the main branch. [#23156](https://github.com/vllm-project/vllm-ascend/pull/23156)
- **Layerwise Reload** — In v0.34.0, Kimi-K3 and Kimi-K3.1 do not support layerwise reload. See backport PR [#26526](https://github.com/vllm-project/vllm-ascend/pull/26526).
- **Low-Precision Weight Updates** — Full low-precision weight updates are unavailable in v0.34.0. vLLM Ascend tracks this work in [RFC #28096](https://github.com/vllm-project/vllm-ascend/issues/28096). Upstream users should patch their RL framework using the approach described in the RFC.
- **Batch Invariance** — Batch invariance is unavailable in v0.34.0 because the `batch_invariant_ops` package is still incompatible with PyTorch 2.13. Support will be available once backport PR [#28225](https://github.com/vllm-project/vllm-ascend/pull/28225) is merged.

#### Model-Specific Issues

- **DeepSeek-V4.1 (including DeepSeek-V4.1-Flash)** — The following Engram issues remain in v0.34.0 and have been fixed on the main branch.
  - With CPU offloading enabled, online weight updates may ignore incoming weights and continue to load the Engram table from the initial checkpoint. [#22162](https://github.com/vllm-project/vllm-ascend/pull/22162)
  - With CPU offloading enabled in Model Runner V2, inference workers enable sharing whenever `DP > 1` or `PCP > 1`, even with `dp_shared_memory=false`. The main branch rejects this configuration at startup. [#24129](https://github.com/vllm-project/vllm-ascend/pull/24129)
  - The model may fail to start when Engram offloading is enabled with `--load-format dummy`. [#23870](https://github.com/vllm-project/vllm-ascend/pull/23870)
  - If a collective operation fails during shared UVA initialization, some shared host memory and CANN registration resources may remain allocated. [#24420](https://github.com/vllm-project/vllm-ascend/pull/24420)
