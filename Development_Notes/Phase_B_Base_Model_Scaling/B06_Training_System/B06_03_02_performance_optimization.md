# B06.3.2 — Performance Optimization

> 基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip` + `Structure_Refactoring_092134_patch.zip`（参考合并版本，用户本地是否已应用尚未确认）。整理日期：2026-11-26。
> 本文是源码与既有设计记录的整理，不是本次重新执行测试。真实多 GPU / NCCL 验收延后至 B07-B。

**状态：性能开关已实现；真实 GPU 性能与组合验收待完成**

## 1. 优化顺序

正确性先于速度。BF16 AMP 只改变精度路径，训练可能仍受 Attention、Kernel Launch、DDP 通信、内存或 IO 限制。使用独立配置开关定位实际收益，避免多项同时开启后无法解释变化。

```mermaid
flowchart TD
    A[FP32 基准] --> B[BF16 AMP 基准]
    B --> C[单项开关测试]
    C --> D[数值与性能比较]
    D --> E{稳定且有收益?}
    E -->|否| F[保留默认关闭]
    E -->|是| G[候选优化组合]
    G --> H[复测真实数据与长程稳定性]
    H --> I[冻结配置]
```

| 开关 | 作用及边界 |
|---|---|
| `flash_attention` | 强制 CUDA Flash SDPA，不支持则报错；默认 SDPA 自动选择 |
| `native_gqa` | 无 Cache 路径使用 SDPA enable_gqa；Cache 仍走原 KV 扩展 |
| `bf16_residual` | Autocast 下显式降低 Embedding/Residual dtype，独立检查误差 |
| `compile_model` | 原地 Module.compile，DDP 前编译，保持原始权重键 |
| `fused_adamw` | 原生 fused AdamW，Muon 不变 |
| `gradient_as_bucket_view` | 梯度共享 DDP bucket 存储，实际显存收益待测 |
| `gradient_communication=bf16` | NCCL BF16 压缩 hook，改变通信数值；默认 fp32 |
| `pin_memory` | 固定页内存，配合 CUDA 数据传输 |
| `persistent_workers` | num_workers>0 时复用 worker |

除候选 YAML 的 BF16 AMP 外，其他开关保持默认关闭或 FP32。Fused Linear Cross-Entropy 与 Activation Checkpointing 未实现，不列为已交付。

## 2. Benchmark 执行逻辑

`Workflows/Phase_B_Base_Model_Scaling/workflow02_benchmark_precision.py` 是合成数据入口。云端候选示例（暂缓执行）：

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow02_benchmark_precision --experiment Experiment_Settings/pretraining_configures/exp003_nanochat_d20_561m.yaml --precision bf16 --micro-batch-size 1 --accumulation-steps 64 --warmup 5 --steps 10 --profile
```

保持全局 Batch=256、Context=2048；FP32 对照用 `--precision fp32`。通过 `--optimize flash_attention` 等逐项开启，通过 `--gradient-communication bf16` 单独测通信；多个 `--optimize` 可组合，但必须再复测。先分配 optimizer 状态并预热；编译、profile 的额外步骤不计入正式吞吐。记录实际 kernel、最慢 Rank、峰值 allocated/reserved、有效 Tokens/s 和 loss。

## 3. 验证状态与后续

现有测试覆盖若干功能与数值路径，CUDA Flash/GQA/Fused AdamW 和 compile 专项在 CPU 环境跳过。不能从开关存在推导任何加速百分比。合成数据无法验证真实 IO、长程收敛或成本；最终由 B07-B 决定组合。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

普通模式约153678 tokens/s 不能作为确定性模式估算。Workflow02/11 使用同一 YAML runtime policy；筛选须通过无追踪严格复现、续训和显存余量检查。保留 BF16 基线回退，不保证编译/Flash 一定可用。 详见 [B06.14](B06_14_training_reproducibility.md)。
