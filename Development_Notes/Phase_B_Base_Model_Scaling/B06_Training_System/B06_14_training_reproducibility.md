# B06.14 — Training Reproducibility（训练可复现性）

> **当前状态（2026-11-27）：** EXP001 B08 正式训练、产物收集及最终模型独立备份完成；B09 自动化评价及证据备份完成，人工 G3 质量验收待完成（`B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`）；EXP002/003 未单独放行；正式 SFT 未授权。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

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

- [x] 新版 MacBook 锁定环境全量回归与发布；不再要求 Windows 验收。
- [x] Linux 新发布身份、Workflow11 回归与无追踪确定性 Pilot；从正常入口运行，不使用旧外部注入脚本。
- [x] 实测吞吐、显存、Loss、严格重复和续训、推理、候选 YAML。
- [ ] 独立持久化备份、候选身份/评估协议人工冻结，B08 才可放行。

## 7. 正式实现的云端验收（2026-11-27，独立备份前快照）

- MacBook：`outputs/mac_b0614_20261127T051504Z_78273/local_report.json`；用户终端显示 `LOCAL PASS` 与 `SOURCE RELEASE PASS`，25 个替换、2 个新增文件已应用。新版 pytest 的精确通过/跳过数量尚未提供，不沿用旧版265项作为新版实测数量。
- 正式发布：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip` 及同名 `.release.json`；云端实际部署 `/root/rivermind-data/source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`，发布身份检查 PASS。完整发布 SHA256 和原始 ZIP/receipt 尚未提供本次独立复核；目录名中的哈希前缀不是完整哈希。
- 云端报告：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/readiness_report.json`；用户上传终端日志显示 `GPU_PASS_BACKUP_REQUIRED (B08 NO-GO)`、`strict_repeat=PASS`、`strict_resume=PASS`、`backup_verified=false`、`formal_training_authorized=false`。
- 候选配置：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/EXP001_formal_candidate.yaml`；报告记录 SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710`。候选文件本身尚未提供，正式冻结前须按实际文件及报告核对。

### 7.1 为什么这次结果比诊断更有意义？

普通模式 A/A2 在未恢复前已分歧；带追踪的 det_auto A/B 通过。此次改用项目原生 B06.14 运行时、无外部追踪，按同一配置进行 A 连续8步、A2 独立连续8步、B 暂停4步后恢复至8步。两组严格比较均 PASS，原容差 rtol=1e-4、atol=1e-5 不变。说明在本次硬件/软件、真实语料与配置下，确定性策略满足既定训练可复现性要求；不是证明跨设备、跨版本、所有长程运行逐位一致，也未识别出唯一非确定性算子。

### 7.2 实际候选与性能

| 项目 | 已验收候选 / 计划约束 |
|---|---|
| 模型 | EXP001 MyModel-MiniMind，104,030,976 参数；方案 A 系统级对比 |
| 硬件 | 2× RTX 4090，驱动报告每卡49,140 MiB；SYS 跨 NUMA |
| 软件 | PyTorch 2.15.0+cu132，CUDA runtime 13.2 |
| 计算 | BF16 AMP + Native DDP + deterministic=true + compile_model |
| 显式优化 | 只选 compile_model；未选择 native_gqa、flash_attention、fused_adamw；自动 SDPA 后端仍可启用 |
| 批量 | 每卡 micro=16，DP=2，accumulation=4；Global Batch=128，context=512 |
| 训练计划 | seed42，Muon+AdamW，LR 3e-4，10705 steps，701562880 tokens；原预算不改 |
| 策略 | warn_only=false，CUBLAS_WORKSPACE_CONFIG=:4096:8，NVIDIA_TF32_OVERRIDE=0，cudnn.benchmark=false，matmul_precision=highest，cudnn.allow_tf32=false |

批量16是本轮固定候选，而非确定性模式下全范围 Micro Batch 搜索证明的全局最优。正式训练与恢复须保持已验收的运行时策略、候选配置、数据身份及并行拓扑一致。

| 指标 | 实际报告 |
|---|---:|
| 选中候选短程 Benchmark | 136716.6286944621 tokens/s |
| Benchmark step | 479.3564661871642 ms |
| Benchmark warmup / measurement | 5 / 10 steps |
| Benchmark loss | 6.5061354637146 |
| Peak allocated | 6645886464 bytes（约6.19 GiB） |
| Peak reserved | 7067402240 bytes（约6.58 GiB） |
| 真实语料稳定训练吞吐 | 144964.54275092555 tokens/s |
| Pilot validation loss | 8.572641372680664 |
| Pilot perplexity | 5285.071212558654 |
| 预计正式训练净时长 | 1.3443189215766596 h（约1小时21分钟） |
| 预计净训练费用 | 5.377275686306638 CNY（整机4元/h） |

估算公式：701562880 ÷ 144964.54275092555 ÷ 3600；费用再乘4。仅计稳定真实训练 step，不含编译、I/O、Validation、Checkpoint、重启及租用计费取整等开销。Pilot 为8步、4步暂停的功能验收，PPL 不代表最终 Base Model 质量；与不同 Tokenizer 的参考模型不能直接比较 PPL，后续可采用共同原始文本 BPB 与统一生成/任务评估。普通模式 Compile 短测153677.5369424038 tokens/s，确定性短测约低11%；两轮非严格性能消融，不将全部差异归因于确定性。

### 7.3 当前结论

- [x] B06.14 本地源码更新、锁定环境回归与发布（用户实测终端 PASS）。
- [x] 目标 Linux 发布身份及依赖检查，Workflow11 规定回归与必需 DDP/BF16 验证。
- [x] 333项冻结资产（62157003149 bytes）目标身份复核；此前双卡各28 GiB显存读写 PASS。未证明全部显存或长时间满载绝对稳定。
- [x] EXP001 确定性模式正常训练入口 A/A2/B、原容差严格比较、优化前后短程 Loss、显存余量、推理及候选生成（Workflow11 完整 GPU-only 成功）。
- [ ] 独立持久化备份及恢复/身份验证；不能用同实例数据盘内副本冒充独立备份。不得提前释放实例。
- [ ] 核对真实候选 YAML、发布与完整验收报告、数据/参考版本、评估协议；人工冻结并明确授权后才使用正式训练入口。
- [ ] B08：EXP001 10,705 steps 正式预训练；保存 Checkpoint、日志与训练状态；正式训练尚未启动。
- [ ] B09：模型质量评估与产物验收；用户确认通过才启动 EXP002，再 EXP003。

B06.14 的实现和 EXP001 技术验收已完成。无需为该配置重复搜索或修改核心算法；若改变运行时策略、版本、硬件拓扑等，应重新评估相关验收证据。B08 仍 No-Go。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史快照）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

B06.14 实现及短程 strict_repeat/strict_resume 验收结论不变。独立归档备份已通过，B08 已由操作者明确授权并以冻结 deterministic 候选启动。正式 Step 10 loss 8.918522834777832，tokens/s 148564.03690032466，PID 35391；此为启动证据，不是长程可复现性证明。不得放宽原容差或在续训中改变计算策略。B08 长程质量、checkpoint 与 B09 尚待验收。详细记录见 B07/B08 笔记。

## 2026-11-27 — EXP001 正式预训练与 B09 自动化评价完成（最新状态）

证据：`Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar`（2,703,360 bytes，SHA256 `2a56222371e8d3cc1418e179b719b1329ed633752073ffa172ada577026438b7`，归档内部21个清单文件逐项哈希通过）；云端终端提供 B08 status/collect 与 B09 远端读回 PASS。已核验本地归档，不代表重新连接服务器或独立恢复远程文件。

B06.14 短程 strict_repeat / strict_resume PASS 的证据与原容差保持不变。EXP001 在冻结 deterministic BF16 + Native DDP + compile 配置下完成10705步。最终权重加载及同验证子集复算成功，绝对 Loss 差约3.67e-7，KV Cache greedy smoke PASS。这是长程运行及最终加载证据，不是另一次长程 A/A2/B 或位级复现试验；不能据此声称全部长程梯度/优化器状态严格等价。详见 B08/B09。
