# B06.14 — Training Reproducibility（训练可复现性）

## 1. 为什么有这个阶段

原目标：A 从 Step 0 连续训练到 8，B 从 Step 0 到 4 保存 Checkpoint，关闭进程，再恢复到 8。同条件下，训练指标、模型、优化器、RNG 及数据调度应满足原有严格标准。`rtol=1e-4, atol=1e-5` 未改变，整数、身份、采样等仍要求一致。严格数值容差通过不等于每个浮点数逐位相同。

真实 EXP001（104,030,976 参数、双 RTX 4090 48GB、BF16 AMP、Native DDP）暴露了普通 CUDA 模式的不可复现性。即使没有恢复 Checkpoint，两次独立连续训练也会分歧。不是把所有差异简单归因于 Checkpoint 或 Compile。

## 2. 三个概念

- Seed 固定随机数序列（初始化、数据打乱等）；RNG State 用于记录已经消耗到哪里。
- Deterministic Algorithms 约束计算算法：有限精度浮点加法的顺序可能改变舍入结果。例如 FP32 `(1e8-1e8)+1` 与 `1e8+(-1e8+1)` 可得到 1 和 0。部分 GPU 并行归约或原子累加的次序可能不稳定。
- Checkpoint 保存模型、优化器、配置、步数、数据身份、采样位置和 RNG；正确恢复状态不保证底层算子在后续执行中完全可复现。

Forward → Loss → Backward → Optimizer 更新权重 → 下一步 Forward。计算差异可能逐步改变训练轨迹。固定 Seed 并不能消除算子的非确定性。确定性计算不消除舍入误差，也不承诺跨硬件、跨 PyTorch/CUDA 版本完全一致。

## 3. 实际诊断证据（2026-11-27，用户提供报告）

| 模式 | 对比 | 输入 Batch | 暂停点及最终模型/优化器 | 严格指标 |
|---|---|---|---|---|
| 普通 BF16 | 连续 A vs 连续 A2 | 两 Rank 各32个 Batch 一致 | FAIL | FAIL，第3/7步 grad_norm |
| 普通 BF16 | 连续 A vs 断点 B | 一致 | FAIL | FAIL，第3/7步 |
| det_auto BF16 | 连续 A vs 断点 B | 一致 | PASS | PASS |

来源：云端 `readiness/exp001_resume_diagnostic_20261127T045445Z_77281/summary.json`（用户上传的终端报告）。普通模式 A/A2 第3步 grad_norm 1.1884560585 vs 1.1886314154；差异在恢复之前已出现。普通模式的模型/RNG/数据身份比较不应混淆：模型权重和优化器不一致，RNG、实际输入序列及调度标识一致。确定性模式保持 SDPA 自动选择，`CUBLAS_WORKSPACE_CONFIG=:4096:8`、禁用 TF32、deterministic=True。加载瞬间追踪中的 model/optimizers/rng checks 为 null，未直接证明瞬时状态相等；不宣称已定位单一算子。诊断带额外追踪，不代替无追踪正式候选验收。普通模式短测约 153678 tokens/s 的结果不可直接用于确定性模式成本预测。

## 4. 本轮实现：调用 PyTorch，不自研底层算法

`TrainingConfig.deterministic` 是布尔字段，默认 False。配置解析复用 `build_training_config`，无需额外 YAML parser。正式候选新 YAML 使用 `training.deterministic: true`；原三组冻结模板不修改。

`parallel02_runtime.configure_deterministic_runtime` 在 Device/DDP 初始化前、每 Rank 调用：

```python
# CUDA 初始化之前；从新训练进程启动。
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=False)
```

`pipeline08_pretrain` 统一传递策略，`Trainer` 拒绝声称启用确定性但未设置的运行时。Workflow02 使用同一 YAML 和 runtime；Workflow03 可通过 `--deterministic` 运行小模型 DDP 对照；Phase A 的严格续训专项也使用公共函数。Manifest 的每个 session 记录实际 runtime_policy，Checkpoint 保存 training_config 字段。续训不得改变 deterministic 或实际策略；缺字段的旧 Checkpoint 仅允许普通模式兼容加载，并提示无法验证历史策略。确定性模式须从新训练开始，不将旧普通模式 Pilot 当成恢复依据。环境变量及 backend 是进程级设置；正式运行/续训每次从独立进程启动，不在同一 CUDA 进程切换模式。

BF16、DDP、Muon、AdamW、RoPE、Attention、数据采样、优化器和梯度计算本身不重写。确定性计算可以与 Flash/Compile 共存，但必须实测。未支持的算法在严格模式会报错，不允许仅警告后继续。性能影响以确定性模式重新测量。

## 5. B07-B 新验收与 B08 边界

Workflow11 在生成的新候选 YAML 上应用 deterministic，验证 Benchmark 实际策略及 Pilot Manifest，连续 A、独立重复 A2、暂停/恢复 B 均需通过原容差，保留显存余量和短程 Loss 对照。最多两组最快候选并保留 BF16 基线回退。结构/身份/运行时错误和子进程错误不得掩盖。可选 `--fixed-micro-batch 16` 复用已诊断批量，DP=2、累积4、Global Batch=128。保留 EXP001 10705步/701562880 tokens/seed42/学习率3e-4/Muon+AdamW，正式预算不改变。该固定批量不声称在确定性模式下全局最优。

允许明确 `--gpu-only` 进行技术验收；此时 `backup_verified=false`，成功状态 `GPU_PASS_BACKUP_REQUIRED`，不是正式训练许可。实际独立备份通过后方可进行最终人工冻结，`formal_training_authorized` 始终 false；Workflow04 `--confirm-formal` 仍为人工确认入口，不是自动授权。任何失败均保留新报告目录。源数据 333 项与历史验收 Evidence 的字节保持不变。

## 6. 验证任务

- [ ] 新版 MacBook 锁定环境全量回归与发布；不再要求 Windows 验收。
- [ ] Linux 新发布身份、全量回归及无追踪确定性 Pilot；从正常入口运行，不使用旧外部注入脚本。
- [ ] 实测吞吐、显存、Loss、严格重复和续训、推理、候选 YAML。
- [ ] 独立持久化备份、候选身份/评估协议人工冻结，B08 才可放行。
