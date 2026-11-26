# B06.11 — Training Monitoring & Verification

> 2026-11-26；基准 `094344.zip` + B06.10 补丁。采用方案 C：PyTorch + CSV + 可选 WandB。真实多 GPU / NCCL 和 GPU 性能验收留到 B07-B。

## 1. 为什么需要监控

B06.10 验证参数更新正确。长程训练还需要观察是否收敛、是否出现数值异常、每秒处理多少 Token、是否有显存压力、续训日志是否与模型状态匹配。已有 Trainer 返回全局平均训练 Loss、裁剪前 Gradient Norm、两优化器 LR；Evaluator 已按有效 Token 加权计算 Validation Loss / PPL。因此不另写 Metrics 或自研可视化平台。

## 2. 设计及数据流

```mermaid
flowchart TD
    A[现有 Trainer.train_step] --> B[Loss / Grad Norm / LR]
    C[现有 Evaluator] --> D[Validation Loss / PPL]
    E[PyTorch CUDA API + perf_counter] --> F[时间和显存]
    B --> G[TrainingMonitor]
    D --> G
    F --> G
    G --> H[Rank 0 CSV]
    G --> I[可选 WandB]
    A --> J[原有 Console]
```

- `pipeline10_monitor.py`：标准库 CSV、计时、PyTorch 显存、DDP MAX 聚合、可选 WandB、恢复时日志回滚。只有 Rank 0 写日志。
- `pipeline07_trainer.py`：仅在外层 `train()` 调用 monitor；保持 `train_step()`、模型参数更新、梯度裁剪、调度和 checkpoint 保存时机不变。
- `pipeline08_pretrain.py`：训练入口创建/关闭 monitor；验证集使用独立 batch 配置。
- `pipeline01_configure.py`：增加 `eval_batch_size`、`log_csv`、`wandb_project`。
- `pipeline05_checkpoint.py`：严格续训检查有效验证 batch；旧 checkpoint 缺少该字段时以原 micro batch 作为默认。日志配置不影响严格续训字段。

## 3. 指标的计算口径

固定长度、无 padding、循环采样的正式预训练：

`tokens_per_step = micro_batch_size × gradient_accumulation_steps × context_length × DP size`

`tokens_seen = global_step × tokens_per_step`，恢复时包含历史已经完成的 Token，不假设 CSV 覆盖历史每一步。这里是已处理 Token 数（重复采样也计入），不是去重语料规模。监控仅支持该固定长度循环 Batch 合同；普通有限 DataLoader 仍可无 monitor 训练。

`window_steps`：从上一次 train 日志起完成的优化器步数；`step_time_s`：窗口内训练时间最大 Rank 值 / window_steps；`tokens_per_s`：窗口全局 Token 数 / 最大 Rank 训练时间。Train loss、grad norm、LR 是当前记录步的指标，而非窗口平均。计时包含取 Batch、Forward/Backward、通信、优化器及已有指标读取，不直接计入外层验证、保存、日志；DDP 等待可能反映先前其他 Rank 的延迟。只在日志窗口末尾和最终总结显式 CUDA 同步，并对时间及峰值显存进行一次 MAX 聚合；不是每个 micro batch 加通信。

`peak_allocated_bytes`、`peak_reserved_bytes` 是本会话以来各 Rank 最大 PyTorch allocator 峰值（可包含验证及保存过程，不等于系统总显存）。CPU 留空。`session_train_s` 为本会话累计训练时间的最大 Rank 值；`session_wall_s` 为 monitor 初始化后至记录点的最大 Rank 墙钟耗时；最终 summary 在最终保存之后记录，不包含模型构建、数据指纹扫描、恢复加载、WandB 初始化/关闭、进程清理。时间与显存统计未经真实 NCCL 验收。首步编译/预热可能计入在线监控，不用于宣称稳态加速；性能对照继续使用 `workflow02_benchmark_precision.py` 的专用预热/计时流程。

## 4. 配置和使用

`TrainingConfig` 或现有 YAML `training` 段可设置（原三组 YAML 不改）：

```yaml
log_interval: 10
log_csv: true
eval_interval: 500
eval_batches: 50
eval_batch_size: null
wandb_project: null
```

`eval_batch_size: null` 沿用 micro batch；独立设值后需保持整个实验固定。已有验证 DataLoader 无 shuffle，Rank 0 使用原始 GPT 评估同一固定前 N 个 batch；改变 batch size 会改变最多评估的样本范围，正式比较时需固定范围。

默认 `run_pretraining(save_checkpoints=True)` 在 `checkpoint_dir/training_metrics.csv` 记录 train、eval、summary 三类行。`log_csv=False` 且 `wandb_project=None` 关闭监控；`save_checkpoints=False` 且无 WandB 默认不落盘，直接调用 `Trainer.train()` 仍可不传 monitor。WandB 配置时同时保留 CSV 作为原始记录；仅 Rank 0 懒加载 SDK。需要自行在选用的环境安装兼容 WandB 并设置认证（或 `WANDB_MODE=offline`），不修改本项目依赖锁。WandB 实际服务/SDK 尚未验收，专项测试只模拟 SDK；每次启动/恢复独立 run，以 `global_step` 为横轴，不尝试覆盖远端历史；CSV 才是回滚后权威本地记录。同步 SDK 调用前后复用原 RNG 捕获与恢复；不保证第三方后台线程对 RNG 的影响。

## 5. 续训

新训练必须使用不存在 CSV 的输出目录，防止覆盖之前实验。恢复原目录时，CSV 原子重写，保留 `step <= checkpoint.global_step` 的记录；后续从下一步追加。若恢复到新目录，只记录新执行的步数，不补造历史。`session_start_step` 区分会话；同一步 train/eval/summary 是不同事件，不属于重复。会话时间不从 checkpoint 恢复。日志是辅助产物，不提供跨进程事务保证；崩溃后若 CSV 格式损坏需先检查。共享单节点文件系统下每个实验应有独立输出目录，不支持多个训练任务同时写一份 CSV。

## 6. 验证

新增 `Test/test_phase_B/test_phaseb07_training_monitor.py`，真实小模型验证 CSV/回滚、无旧日志恢复、独立 eval batch/旧 checkpoint、模拟 WandB 指标和 RNG。扩展现有 `test_ddp_pretraining_entry` 验证真实 CPU Gloo 双进程仅一份 CSV、全局 Token 计数、恢复产物。复用原 benchmark 和 DDP workflow，不另造重复的监控框架。

```powershell
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb07_training_monitor.py -v
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k ddp_pretraining_entry -v
uv run --no-sync python -m pytest Test -q -k "not test_cuda_compile_preserves_parameter_identity"
```

本次实测：Linux PyTorch 2.10.0+cpu，Phase B + Phase A Model/Training `103 passed, 2 skipped in 60.23s`（含 4 个新增专项及双进程 Gloo Memmap CSV/恢复，CUDA 跳过）。全量 collect-only 因缺 tiktoken 出现 3 errors，不能称全量通过。用户 Windows 基线 B06.10 为 177 passed、1 deselected；本次增加 4 个测试，预期用户本地排除原 Triton 用例时 181 passed、1 deselected，未实测。

真实四卡时间/显存、WandB SDK/服务、正式 Pilot 仍待验收。下一步 B06.12。


## 113445 合并交付补充

CSV/WandB 独立配置；日志和评估边界采用 Rank 0 错误传播。 详见 [B06 Final Hardening](B06_13_final_hardening.md) 和 [B07 手册](../B07_local_pilot_and_cloud_readiness.md)。原历史测试证据保持不变。
