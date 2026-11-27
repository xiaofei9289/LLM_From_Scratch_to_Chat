# B06.3.1 — BF16 Mixed Precision

> 基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip` + `Structure_Refactoring_092134_patch.zip`（参考合并版本，用户本地是否已应用尚未确认）。整理日期：2026-11-26。
> 本文是源码与既有设计记录的整理，不是本次重新执行测试。真实多 GPU / NCCL 验收延后至 B07-B。

**状态：已实现；CPU 功能证据存在；实际 CUDA 稳定性待验证**

## 1. 为什么从全 FP32 转向 BF16 AMP？

全 FP32 简单，适合作为数值和正确性基准。正式训练希望利用 GPU 的低精度矩阵计算能力并减少部分激活内存，同时保留高精度主权重和优化器持久状态。采用 autocast 而不是将整个模型转换为 BF16。

```mermaid
flowchart TD
    A[FP32 主权重] --> B[Autocast Forward]
    B --> C[按算子策略选择 BF16 或 FP32]
    C --> D[Cross Entropy]
    D --> E[退出 Autocast / Backward]
    E --> F[FP32 参数梯度累积与 DDP 同步]
    F --> G[Muon + AdamW]
    G --> A
```

| 对象 | 当前设计 |
|---|---|
| 模型参数 | FP32 |
| Forward / loss | BF16 autocast 决定各算子精度，并非所有算子 BF16 |
| 参数梯度、累积 | FP32 |
| 优化器持久状态 | FP32（内部算术精度另行记录） |
| Residual Stream | 默认 FP32；可独立启用 bf16_residual |
| 梯度通信 | 默认 FP32；可独立选择 BF16 |
| GradScaler | 不使用 |

BF16 的指数范围与 FP32 相同，因此不采用 FP16 常用的动态 loss scaling；这不意味着 BF16 不存在数值误差或 NaN 风险。

## 2. 实现

`pipeline01_configure.py` 中 `precision` 默认 fp32；三组实验 YAML 候选 bf16。Trainer 在 `torch.autocast` 内执行 forward/loss，backward 位于 autocast 外但仍在 no_sync 范围中。评估传递同样的 amp dtype。RMSNorm/RoPE 保留内部 FP32 计算；CUDA BF16 路径检查设备原生支持。Checkpoint 校验 precision 及性能配置，防止严格续训期间改变精度路径。

## 3. 验证与边界

`Test/test_phase_B/test_phaseb04_mixed_precision.py` 验证 dtype、GQA 梯度、BF16 resume、旧配置默认值和候选 YAML；其中 CUDA 专项需要 GPU。CPU BF16 功能结果不能预测 H100 或 RTX PRO 6000 的吞吐。

云端先用相同全局 Batch、Context 和数据顺序比较 FP32/BF16，记录 TF32 设置、loss、梯度范数、峰值显存、吞吐及非有限值。BF16 AMP 与 BF16 通信、低精度 residual 必须分别验证，不一次性打开。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

BF16 不等于非确定性，FP32 也可能不确定。普通模式的真实模型失败，确定性 BF16+DDP+自动 SDPA 诊断通过；无需将 BF16 改回 FP32。 详见 [B06.14](B06_14_training_reproducibility.md)。
