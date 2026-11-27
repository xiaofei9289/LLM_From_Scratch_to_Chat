# B06.4 — Distributed Checkpoint & Strict Resume

> 基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip` + `Structure_Refactoring_092134_patch.zip`（参考合并版本，用户本地是否已应用尚未确认）。整理日期：2026-11-26。
> 本文是源码与既有设计记录的整理，不是本次重新执行测试。真实多 GPU / NCCL 验收延后至 B07-B。

**状态：已实现；历史 CPU Gloo FP32/BF16 复测有记录；真实 GPU 待验收**

## 1. 问题：为什么仅保存模型权重不够？

训练恢复要同时重建权重、两优化器内部状态、学习率进度、数据位置与随机状态。DDP 的模型和优化器在各 Rank 等价，但各 Rank RNG 可以不同；只保存 Rank 0 RNG 会改变其他 Rank 的随机轨迹。

## 2. 保存及恢复过程

```mermaid
flowchart TD
    A[完成一次 optimizer step] --> B[所有 Rank 捕获自己的 RNG]
    B --> C[gather_object 到 Rank 0]
    C --> D[保存 raw GPT / Optimizers / Step / Config / 身份 / 拓扑 / RNG]
    D --> E[临时文件替换正式 checkpoint]
    E --> F[广播保存结果]
    F --> G[继续训练或退出]
    G --> H[重新启动 相同拓扑]
    H --> I[各 Rank 读取共享 checkpoint]
    I --> J[检查身份与训练配置]
    J --> K[恢复模型 优化器 本 Rank RNG]
    K --> L[按 Global Step 重建采样起点]
    L --> M[下一次参数更新]
```

| 字段 | 当前设计 |
|---|---|
| `model` | raw GPT state_dict，无 DDP module 前缀 |
| `optimizers` | AdamW 和 Muon state_dict |
| `global_step` / `data_schedule` | 完成的更新步数及采样策略 |
| `model_config` / `training_config` | 结构及续训关键超参数 |
| `tokenizer_sha256` / `dataset_sha256` | 数据与词表身份 |
| `parallel_topology` | DDP 策略、DP/TP/PP、设备类型 |
| `rank_rng_states` | 各 Rank Python、NumPy、Torch CPU、本地 CUDA RNG |
| 单卡旧格式 | `rng_state`，不带分布式拓扑 |

只有 Rank 0 写完整文件。各 Rank 都进入保存通信，并收到保存成功或失败结果。共享文件系统上，各 Rank 恢复时直接读同一文件；`weights_only=True`，CPU map_location。Dataset 指纹由 Rank 0 计算并广播，依赖同一份不可变共享数据。

## 3. 为什么按 Global Step 恢复？

例：完成 600 步，micro batch=2，accumulation=4，DP=4。全局已消费样本数为 600×2×4×4=19,200，恢复到位置 19,200，各 Rank 再叠加自己的偏移。预取位置可能超前于实际训练，因此不直接保存预取游标。Scheduler 无状态，使用相同 Global Step 和训练计划计算 LR；更改 max_steps 等关键配置不属于严格续训。

## 4. 具体代码与验证

- `pipeline05_checkpoint.py`：保存/加载、指纹、RNG、拓扑及严格字段校验。
- `pipeline07_trainer.py`：所有 Rank 保存通信、raw model、恢复 sampler。
- `pipeline08_pretrain.py`：分布式入口和 Dataset 身份。
- `Test/test_phase_B/test_phaseb05_distributed_checkpoint.py`：拓扑不匹配拒绝，FP32/BF16 CPU Gloo。
- `Workflows/Phase_B_Base_Model_Scaling/workflow03_verify_distributed_resume.py`：微型 GPT 连续训练与中断恢复比较，检查恢复权重、随机数、下一批数据、指标及最终 optimizer/model state。

```bash
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb05_distributed_checkpoint.py -k topology -v
```

环境支持时运行同文件全部测试（CPU Gloo）。历史 B06.4 交付报告：首轮 92 passed、1 failed、2 skipped；修复状态比较函数后相关 8 项通过，合并口径为 93 passed、2 skipped，不是单次全量日志。结构整理后包含 DDP 的更广泛运行超时，不能沿用旧结果当作最新回归。

## 5. 边界与云端验收

限定相同拓扑、设备类型、严格配置、共享文件系统与确定性数据；不支持改变卡数、分片恢复、随机增强。旧 checkpoint 缺少必要身份或配置时可能允许兼容加载并提示，不能宣称严格等价。GPU 浮点差异按约定容差验证，非无条件逐位一致。Step05 实际加载 DDP checkpoint 必须补测，格式兼容不等于已运行通过。

云端命令及证据填写见 [待验收清单](../../Pending_Verification.md)。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)


## 113445 合并交付补充

新增正式候选最近三份 checkpoint 保留策略；底层默认关闭。 详见 [B06 Final Hardening](B06_13_final_hardening.md) 和 [B07 手册](../B07_local_pilot_and_cloud_readiness.md)。原历史测试证据保持不变。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

原容差 rtol=1e-4, atol=1e-5 不变。先比较两次独立连续训练再比较暂停恢复；真实模型普通 A/A2 在第3步已出现 grad_norm 差异。确定性模式通过原标准，未证明某个单一算子。Checkpoint 新字段 deterministic 必须一致；缺字段旧 checkpoint 仅普通模式兼容并警告，不能当确定性续训起点。Manifest 同时绑定实际策略。 详见 [B06.14](B06_14_training_reproducibility.md)。
