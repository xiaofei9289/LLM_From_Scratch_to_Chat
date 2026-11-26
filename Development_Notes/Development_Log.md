# Development Log — 项目开发过程记录

> 当前基准：`LLM_From_Scratch_to_Chat_20261126_162254.zip` + 已确认覆盖的 B07-A.1 文档；本次追加 B07-A.2 验收。更新日期：2026-11-26。
> 历史开发记录按当时状态保留；最新结论见本文件末尾的 B07-A.1 验收记录。本文核对用户实测日志及源码，不代表本次独立重跑测试。

## 1. 记录规则

本文件按时间追加实际开发事件，记录基准、问题、决策、交付与证据，不替代 [Project Roadmap](Project_Roadmap.md) 或阶段原理笔记。不编造历史 commit、测试日志或精确时间。相同日期的条目按开发依赖顺序排列，未必对应精确时刻。源码已存在、补丁已交付、用户已合并、测试已通过是不同状态。

## 2. 历史记录（根据已有文件回填）

### 2026-11-25 — Phase A 基础流水线冻结

- 范围：Step00 Corpus → Step01 BPE → Step02 Data → Step03 GPT → Step04 Training → Step05 Inference。
- 关键决策：独立 Corpus 消除双向依赖；不可变 Dataset + 指纹；循环采样；Muon/AdamW + 无状态 Scheduler；原子保存与 RNG 恢复；KV Cache 归模型层、推理调度归 Step05。
- 证据：原 [最终验收](Phase_A_Base_Pipeline/Project_Final_Verification.md) 记录 140 passed in 6.27s，CPU/CUDA E2E 各 12/12；595/595 是重复覆盖的阶段检查，非独立测试数。历史 commit `b43fa7b`、tag `v0.1.0-base-pipeline` 为文档记载，未重新访问 Git 验证。
- 边界：功能验收不等于模型质量合格，不等于分布式训练验收。

### 2026-11-25 至 11-26 — Phase B 设计与模型规模

- B00–B05 形成三组系统级对照：EXP001 MiniMind 104M、EXP002 Nanochat 185M、EXP003 经典 d20 561M；d32 取消。保留自研核心模块、候选 YAML 及各自参考语料；正式数据、词表、训练量和评估阈值仍待核对。
- 最终训练路线：四卡 Native DDP、DP=4/PP=TP=1；RTX PRO 6000 或 H100 候选。B06.5–9 暂缓，不作为 B07/B08 前置条件。
- 依据：[B00](Phase_B_Base_Model_Scaling/B00_overview.md)、[B05](Phase_B_Base_Model_Scaling/B05_model_scaling.md)、[B06](Phase_B_Base_Model_Scaling/B06_training_configuration.md)。

### 2026-11-26 — B06.1–3 并行基础与 DDP

- 实现拓扑/DeviceMesh、DP-aware sampler、DDP 包装、no_sync 累积、全局 loss、Rank 0 评估。核心文件 `pipeline09_parallelism/`、`data06_data_loader.py`、`pipeline07_trainer.py`、`pipeline08_pretrain.py`。
- B06 主文档记录历史 PyTorch 2.10 CPU 双进程相关 52 项通过；未执行 NCCL 或正式模型规模训练。
- 学习笔记：[Runtime](Phase_B_Base_Model_Scaling/B06_Training_System/B06_01_parallel_runtime.md) · [Sampler](Phase_B_Base_Model_Scaling/B06_Training_System/B06_02_distributed_sampling.md) · [DDP](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_native_ddp.md)。

### 2026-11-26 — BF16 AMP / 性能开关

- 正式候选由全 FP32 改为 BF16 AMP，保留 FP32 主权重/梯度/优化器持久状态，不使用 GradScaler；FP32 对照保留。各性能优化独立开关，不提前承诺加速。
- 基准 `090109.zip`；源码包含混合精度测试和 benchmark Workflow。历史交付报告记载 91 passed、2 skipped（局部 CPU，非全量；缺 tiktoken），真实 CUDA 验收未进行。
- 学习笔记：[Mixed Precision](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_01_mixed_precision.md) · [Performance](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_02_performance_optimization.md)。

### 2026-11-26 — B06.4 Distributed Checkpoint

- 交付 `B06_4_Distributed_Checkpoint_patch.zip`，随后在最新完整 `092134.zip` 中确认存在实现与测试。
- Rank 0 原子保存 raw GPT、两优化器、配置、身份、Global Step；汇集各 Rank RNG 与拓扑；恢复按全局位置重建 sampler。共享文件系统、相同拓扑限定。
- 历史交付报告：初次 92 passed、1 failed、2 skipped；修复 optimizer state 字符串比较后相关 8 项通过，合并口径 93 passed、2 skipped。非单次全量、非新结构回归；GPU、真实推理加载仍待验证。
- 依据：[Checkpoint 学习笔记](Phase_B_Base_Model_Scaling/B06_Training_System/B06_04_distributed_checkpoint.md)。

### 2026-11-26 — Structure Refactoring

- 基准 `092134.zip`；交付 `Structure_Refactoring_092134_patch.zip` 与调整说明。新增/迁入 21 文件（18 个空 __init__.py），替换 18 文件；需删除 3 个旧路径。统一 regular package、Test 包、dataset 入口、Phase A 环境/Corpus Workflow；保留 Phase B 扁平布局和训练算法。当前源码无 archive，不处理。
- 历史调整说明：regular package 25 个；Wheel 成功、92 个预期 Python/YAML 文件均保留、Test 排除。85 passed/2 skipped 与 12 passed/3 deselected 是不同运行；合计 97 passed，非一次全量。全量收集缺 tiktoken，另缺 pyarrow；含 DDP 的更广泛运行超时。锁定环境与真实 CUDA/NCCL 未重验。
- 用户本地是否应用补丁、删除旧路径、完成全量回归和独立 Git commit 尚未确认。详见 [结构整理历史交付说明](References/Structure_Refactoring_092134.md)。

### 2026-11-26 — 文档体系补齐（本轮）

- 新增开发日志、待验收清单、六份 B06 已实现阶段学习笔记、三份待开发模板；更新 README 和 B06 索引链接，保留原历史结果与路线。
- 本轮只做文档整理和源码对照，不改算法、不重新运行训练测试、不声称用户本地已应用。
- 下一开发：B06.10 → B06.11 → B06.12 → B07-A；真实多卡集中 B07-B。待办见 [Pending Verification](Pending_Verification.md)。

### 2026-11-26 — B06.10 Distributed Optimizer Semantics

- 基准：`LLM_From_Scratch_to_Chat_20261126_094344.zip`。已从完整源码确认 B06.4、结构整理及开发笔记均已合并，三个旧路径已移除；此前条目所述合并未确认是历史状态。Roadmap 记载结构整理 commit `8f66e38`，未独立核验 Git。
- 决策：方案 B，保持生产训练代码与 YAML 不变，补充优化器语义专项验证，而非重新实现 Muon/AdamW。
- 新增 `Test/test_phase_B/test_phaseb06_distributed_optimizer.py`；修改 `test_phaseb03_ddp.py`、`workflow01_verify_ddp.py`；更新 README、Roadmap、B00、B06 主文档、B06.10 学习笔记、Development Log、Pending Verification。
- 实际环境：Linux Python 3.13.5 / PyTorch 2.10.0+cpu；OMP_NUM_THREADS=1、MKL_NUM_THREADS=1。不是项目锁定环境。
- `python -m pytest Test/test_phase_B/test_phaseb06_distributed_optimizer.py -q`：最终 5 passed in 1.95s（增加实际 step 输入梯度快照后复测）。`python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k native_ddp -q`：2 passed, 4 deselected in 13.41s。
- `python -m pytest Test/test_phase_B Test/test_phase_A/test_step04_training.py Test/test_phase_A/test_step03_model.py -q`：99 passed, 2 skipped in 48.36s；这次回归与最后的单设备测试加强并行进行，最终加强版本单独复测 5 项，不把这些计数叠加。包括既有 B06.4 CPU Gloo resume 测试；两项 CUDA 测试跳过。
- `python -m pytest Test --collect-only -q`：163 tests collected, 3 errors（缺 tiktoken，非完整收集数）；因此全量项目未验收。
- 交付 `B06_10_Distributed_Optimizer_094344_patch.zip`，用户本地合并、锁定环境全量回归、当前 Git commit 尚待确认。真实 GPU / NCCL 不执行，见 L06、C03/C04/C05/C10；B06.11 下一步。
- 学习笔记：[B06.10](Phase_B_Base_Model_Scaling/B06_Training_System/B06_10_distributed_optimizer.md)。

### 2026-11-26 — B06.10 用户本地验收

- Windows Python 3.12.13 / pytest 9.2.0，用户提供日志：单设备专项 5 passed in 4.63s；CPU Gloo 初始 TCPStore/libuv 失败，设置 USE_LIBUV=0 后仍失败，后续两次独立 Gloo 专项通过（140.36s、118.75s），修复方式未提供，不推断原因。
- 全量 177 passed, 1 failed in 235.06s；仅 `test_cuda_compile_preserves_parameter_identity` 因 TritonMissing 失败。排除 6 个分布式用例的测试仍有同一失败（171 passed, 1 failed, 6 deselected）。最终用户执行 `uv run --no-sync python -m pytest Test -q -k "not test_cuda_compile_preserves_parameter_identity"`：177 passed, 1 deselected in 169.48s。未执行项不是通过，移入 C08；B06.10 本地验收完成，真实 NCCL 仍待 B07-B。Git commit 未确认。

### 2026-11-26 — B06.11 Training Monitoring & Verification

- 基准：094344.zip + B06.10 补丁；用户当前源码未再次上传，按此基准生成补丁。
- 决策：方案 C，复用 Trainer/Evaluator、标准库 CSV 与原生 PyTorch API，可选 WandB；不新增强制依赖，不改训练更新算法及 YAML。
- 新增 `pipeline10_monitor.py`、`test_phaseb07_training_monitor.py`；修改 configure、checkpoint、trainer、pretrain 与 DDP 入口测试。监控按日志窗口聚合，Rank 0 CSV，恢复时回滚旧日志，独立 eval batch 与旧 checkpoint 兼容。
- 本次 Linux CPU 环境：PyTorch 2.10.0+cpu（与锁定环境不同）。初次新增监控专项 4 passed in 3.17s；最终 Phase B + Phase A Model/Training 回归 `103 passed, 2 skipped in 60.23s`（含双进程真实 Memmap DDP 入口 CSV/恢复，4 项专项包含在 103 内，CUDA 两项跳过）。全量 collect-only 因缺 tiktoken 出现 3 errors、167 tests collected（非完整收集）。
- 具体指标与使用说明见 [B06.11](Phase_B_Base_Model_Scaling/B06_Training_System/B06_11_training_monitoring.md)。用户本地复验待执行，真实 CUDA/NCCL 与真实 WandB SDK 仍待验收。

### 2026-11-26 — B06.12 Experiment Runner & Training Configuration

- 基准：094344.zip + B06.10 + B06.11 补丁；B06.11 用户本地合并与复验未确认。本次不修改其 DDP 启动器。
- 决策：复用现有 Config/Trainer/Monitor/Checkpoint；正式 `target_tokens` 为唯一预算输入，Pilot 显式步数；EXP002/003 原四卡候选训练量不变，EXP001 预算留空。新增 5% 候选 warmup ratio（EXP001 待确认）；路径相对项目工作目录。正式模式必须手工确认云端验收及配置冻结。
- 新增 `Experiment_Settings/experiment_runner.py`、`workflow04_run_experiment.py`、`test_phaseb08_experiment_runner.py`；替换 Loader、三组 YAML、pretrain、B05 模型配置测试及混合精度测试。新增特殊 Token 协议说明，保持现有 BOS/角色 Token 实现。无删除、无新增依赖。
- 记录策略：实际身份校验与 checkpoint 加载完成后 Rank 0 写 resolved config 与 manifest；同一 Run 最新 checkpoint 恢复，拒绝覆盖或改变解析配置；session 仅表示启动，不表示成功。旧底层调用保持兼容；不支持并发写同一 Run。
- 本次 Linux/Python 3.13.5/PyTorch 2.10.0+cpu：模型配置与实验入口专项 `10 passed in 10.65s`；Phase B 全部 + Phase A Model/Training `109 passed, 2 skipped in 65.72s`（包含前述专项、CPU Gloo CLI 与恢复测试，CUDA 两项跳过）。全项目 collect-only：173 tests collected, 3 errors（缺 tiktoken，非完整测试数量；环境也缺 pyarrow）。四卡 EXP002 dry-run 输出 524288 tokens/step、7080 steps、354 warmup，无训练启动。未执行真实 GPU、真实词表编解码和 B07-A。
- CUDA compile 测试增加 `has_triton()` 前置检查；本轮 CPU 无法验证 Windows Triton skip 分支，云端 C08 必须实际通过。详细说明见 [B06.12](Phase_B_Base_Model_Scaling/B06_Training_System/B06_12_training_workflow.md)。
- 下一步：用户锁定环境复验 B06.11/12，进入 B07-A 单设备端到端 Pilot；多卡验收留到 B07-B，正式预算不冻结。

### 2026-11-26 — B06 Final Hardening + B07-A / Cloud Readiness 合并交付

- 基准：用户最新上传 113445.zip；确认 B06.11/12 源码已经合并，不代表用户锁定环境已经复验。
- 修复：离散参数类型、CSV/WandB 独立开关、Rank 0 关键边界异常传播、Checkpoint retention、词表快照、实验状态、实际样本/Token 统计、仅 Pilot 主动暂停。不改变三组模型、优化器和调度算法；原始 BPE/数据/推理模块不变。
- 新增 workflow05/06/07、tiny Pilot YAML、phaseb09 测试；数据准备共用 model.vocab_size/context_length，精确全文审计使用 sqlite3，文件及产物 SHA；正式 HF URL 固定 revision，不引入新依赖。真实 Benchmark 文档及正式预算未冻结。
- Linux Python 3.13.5 / PyTorch 2.10.0+cpu（非用户锁定环境）：首轮旧 Phase B + Model/Training 回归 108 passed, 1 failed, 2 skipped（正式候选测试错误包含新增 FP32 tiny YAML，已限定 exp*.yaml）；随后较广回归（含 Phase A Data）135 passed, 3 skipped, 3 errors in 71.33s，错误为 3 个旧数据 fixture 缺 tiktoken，跳过为 2 CUDA + 新真实 Tokenizer Pilot 缺 tiktoken。最后加强准备报告指纹、清理重复校验并添加污染拒绝测试，复测受影响模块 59 passed, 1 skipped in 20.98s（含 CPU Gloo 故障注入和实验入口）。两次测试有重叠，不累加；最终版本未重跑全部较广测试。
- 用户本地需执行全项目 pytest 及真实小语料 Pilot；Triton、CUDA/NCCL、WandB 真实服务和正式语料吞吐仍待验收。当前环境也缺 pyarrow。
- 参考 [B06 收尾笔记](Phase_B_Base_Model_Scaling/B06_Training_System/B06_13_final_hardening.md) 和 [B07 手册](Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。下一步：用户应用合并补丁 → 全量回归 → 本地 Pilot → 云端准备。
- 用户本地已应用 All_in_One 补丁并入库：Commit `ba1c0d8`；源码包 `LLM_From_Scratch_to_Chat_20261126_132413.zip`。锁定环境全量复验与真实语料 Pilot 仍待执行。

### 2026-11-26 — B07 数据下载与 Dataset 向量化

- 用户最新源码基准：`LLM_From_Scratch_to_Chat_20261126_133612.zip`，SHA256 `a3039b51924a7eff02ae277ea536fc2300fb6836bd96845e66ece3d79bdf63bb`。
- 新增 `hf://` 专用下载路径，明确固定 commit，保留 HTTP/local；复用数据来源校验与 Reader。不改变正式模型 YAML/预算，不新增强制依赖；离线保留原依赖锁，联网后可安装/锁定可选 hf extra。
- Sample Index 使用 offsets/cumsum/searchsorted，分块控制内存；Dataset 使用 concatenate(dtype=int64)/from_numpy，保持索引格式、shuffle、跨文档 X/Y。
- 新增 `Test/test_phase_B/test_phaseb10_data_performance.py`；本地 Linux Python 3.13.5 / NumPy 2.3.5 / PyTorch 2.10.0+cpu，已安装 Hub 1.16.1（真实网络调用未执行）。专项与相关 Phase A/B 回归：46 passed, 1 skipped, 4 deselected in 7.49s；skip 为缺 tiktoken 的真实 Pilot，排除为 Parquet 与 3 个真实 tokenizer fixture（缺 pyarrow/tiktoken）；两条 fork 警告。不是全量验收。原锁 `uv lock --check --offline --python /opt/pyvenv/bin/python` 解析 41 packages 成功。
- 合成 CPU 微基准：100k 文档 context512 索引 0.059844→0.003773s（15.86x）；3000 样本读取 context512 0.131150→0.042390s（3.09x），context2048 0.390887→0.065967s（5.93x），5 轮中位数；不是正式训练吞吐。
- 下一步：用户应用本次增量补丁，联网验证 Hub 下载和可选依赖，运行锁定环境全量回归、真实 Local Pilot，再进入云端真实 IO/性能验证。

### 2026-11-26 — Windows 回归与 Linux 替代验收决策

- 基准 `144326.zip`；Windows 安装并锁定 HF SDK 1.16.1 后，环境 61/61、数据向量化专项 10/10；Local Pilot 专项先 14 passed / 2 failed（GBK 解码与 torchrun TCPStore/libuv）。
- 设置 `PYTHONUTF8=1`、`USE_LIBUV=0` 后 15 passed / 1 failed：真实 Tokenizer/Dataset Pilot fixture 通过，Rank 0 异常传播仍在 launcher 初始化失败，未进入训练。未修改五个分布式测试或核心代码，未声称 Windows 问题已修复。
- 决策：使用 Linux 双卡服务器进行功能替代验收；Windows 跨平台兼容性单独保留，不阻塞 Linux 训练路线。

### 2026-11-26 — B07-A.1 云端环境修复与完整功能验收

- 环境：Ubuntu 22.04.5 LTS；24 CPU 核、116 GB RAM；2 × RTX 2080 Ti（SM 7.5，每卡实际可见 21.66 GiB）；Driver 580.178.04，nvidia-smi CUDA 13.0，PyTorch 2.15.0+cu132 / CUDA runtime 13.2；Python 3.12.13、uv 0.13.10。项目位于 `/workspace/LLM_From_Scratch_to_Chat`。双卡原生 BF16 不支持，本次 GPU 验收采用 FP32。
- 首轮诊断 `./verify_cloud_environment.sh`：19 PASS / 5 FAIL / 3 SKIP；pytest、HF SDK 未声明和未安装，项目环境 Workflow 缺 pytest/packaging；CPU/GPU DeviceMesh 与 FP32 计算已通过。
- 修复命令：`uv add --dev --no-sync "pytest==9.2.0"`；`uv add --optional hf --no-sync "huggingface-hub==1.16.1"`；`uv sync --locked --inexact --extra hf --group dev`；`uv lock --check`；`uv pip check`。锁定 64 packages，安装兼容性检查 62 packages；无需更换驱动/PyTorch。
- 第二轮环境诊断：24 PASS / 0 FAIL / 3 SKIP（两卡原生 BF16 不支持、full 未开启）。项目 Readiness 62/62 = 环境 22/22 + 模块导入 40/40。
- 完整命令：`set -o pipefail`；`./verify_cloud_environment.sh --full 2>&1 | tee cloud_full_verification.txt`。证据：[完整原始日志](../cloud_full_verification.txt)；脚本 [verify_cloud_environment.sh](../verify_cloud_environment.sh)。

| 实测项目 | 结果 |
|---|---|
| Local Pilot 专项 | 16 passed in 36.25s（含 CPU Gloo Rank 0 故障注入、真实 Tokenizer fixture 与独立进程 Pilot） |
| GPU 可见全量 pytest | 212 passed, 2 skipped, 2 warnings in 135.92s |
| CPU/GPU DeviceMesh | 两 Rank 分别读取样本 0–3 / 4–7，通过 |
| 双卡 FP32 DDP | 三步 DDP/Reference Loss 分别为 3.488497、3.454386、3.497199（显示精度一致），专项断言通过 |
| Distributed Optimizer | semantics verification passed |
| DDP Bucket View | 开启后同样通过 DDP 与 optimizer 检查 |
| Distributed Resume | verification passed（同一任务内重建 Trainer，不等于跨 torchrun 重启） |
| 完整脚本 | 29 PASS / 0 FAIL / 2 SKIP |

- 统计口径：16 项专项包含于全量 pytest 的覆盖范围，不叠加；29 项是脚本检查计数，不是 pytest 用例数。pytest 两项 skip 均为 native CUDA BF16 required；脚本两项 skip 为两张卡原生 BF16 检查。没有把 skip 当成通过。
- 警告：DataLoader 多线程 fork 的两条 DeprecationWarning；DDP `broadcast_buffers` FutureWarning（不能直接替换为 `forward_sync_buffers=False`，初始化同步语义不同）。暂不修改，正式环境监控稳定性并评估升级。
- 范围：Linux 双卡 FP32 功能验收通过；尚未验收正式四卡、原生 BF16/Flash/GQA/compile、NCCL 故障传播、真实 HF 网络下载/缓存、真实语料独立运行、正式模型规模吞吐/显存/成本、真实 WandB 服务。Windows launcher 仍待处理。

### 2026-11-26 — 验收基准同步与开发记录更新

- 用户上传 `LLM_From_Scratch_to_Chat_20261126_162254.zip`，SHA256 `a949d91ec18ca94c5aec29179eab0bd3f1c64000f854e5ae53488a96d416693c`（原始输入包）。与 `144326.zip` 比较：修改 `pyproject.toml`、`uv.lock`，新增 `verify_cloud_environment.sh`、`cloud_full_verification.txt`，无删除；核心源码、测试、实验 YAML 不变。
- 当前验收源码基准为 162254；本次仅更新 Roadmap、Development Log、Pending Verification、B07 手册四份 Markdown，未执行新测试、未创建或核验新的 Git commit。用户覆盖后可独立提交文档与已同步依赖。
- 下一任务 B07-A.2：固定真实小语料版本，确认真实 HF 下载及缓存（若使用 SDK），执行 CPU 单设备与单卡 FP32 Pilot，检查身份、暂停/恢复、指标与推理产物。完成后才进入正式语料准备、Cloud Readiness 与四卡 B07-B；不直接开始正式预训练。

### 2026-11-26 — B07-A.2 真实小语料 Pilot 验收

- 源码基准：`162254.zip` + 用户确认已覆盖 B07-A.1 四份文档；新增执行脚本 `run_real_corpus_local_pilot.sh`（云端项目根目录）。未提供新源码 ZIP 或 Git commit，不将文档覆盖视作源码重验。
- 原始证据：`real_corpus_local_pilot.log`（建议保存于项目根目录），SHA256 `dd42d6f509848bf5fb2442d11fd32f38b83c3fd206639310c606b1549ca9b6b2`；上传的 `(1).log` 与原日志逐字节一致，仅为同一次实验。实验目录 `/root/rivermind-data/llm_local_pilot/b07a2_20261126T083337Z_wOshCw`。
- 实际命令：`bash run_real_corpus_local_pilot.sh`（可通过 `set -o pipefail; bash run_real_corpus_local_pilot.sh 2>&1 | tee real_corpus_local_pilot.log` 复验）；脚本复用现有 workflow06/05/04 及 Step00–05，未安装依赖或修改训练算法。CPU 在线，单卡 CUDA FP32 离线复用；独立准备目录、Run ID `pilot_cpu`/`pilot_gpu`。
- 原始语料：`hf://datasets/Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet`；6,357,543 bytes；文件 SHA256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`。确定性文档 hash split，seed 42、val_ratio 0.1，train_limit 1000、val_limit 200。脚本断言精确全文 train/val overlap=0；不等同完整污染审计。文档上限导致最终比例不必等于 90:10。
- 模型：91,968 参数，vocab 280、context 32、DP=1、FP32、compile=False，micro batch 2、accumulation 2；128 tokens/step，4 steps（512 训练 Token 位置/次）。

| 实测项 | CPU | 单卡 CUDA |
|---|---:|---:|
| Train 文档 / Token / 样本 | 1000 / 392590 / 12268 | 相同 |
| Val 文档 / Token / 样本 | 200 / 78027 / 2438 | 相同 |
| Train / Val 可用 Token | 392576 / 78016 | 相同 |
| Step 1–4 Training Loss | 5.6434 / 5.6625 / 5.6142 / 5.6395 | 显示精度相同 |
| Step 2 Val Loss / PPL | 5.6350 / 280.0582 | 5.6350 / 280.0584 |
| Step 4 Val Loss / PPL | 5.6310 / 278.9459 | 5.6310 / 278.9462 |
| 暂停/恢复/最终 checkpoint | Step 2 / Start Step 2 / Step 4 | 相同 |
| 推理 | `The history offfffffff` | 相同 |

- Tokenizer SHA256 `ead8596fbf5637cbe4a0b7c4601cebf2e127e0dafbeafffd376bad21bdc04bc2`；Dataset SHA256 `179e73e1562185a6d2c28969c29d74677a18bf15b57def11906fa1efabfdd598`（包含 validation）。CPU/GPU source identity、统计及两种指纹相同。脚本检查准备/数据 `_SUCCESS`、非空样本、固定 HF URL、manifest completed、sessions paused/completed、step2/4 checkpoint 文件存在、tokenizer snapshot 及推理结果；最终两次 PASS，GPU `HF_HUB_OFFLINE=1` 路径复用成功。
- 结论：B07-A.2 功能验收通过。日志与脚本核对，不是直接审阅云端二进制或重跑。短训练生成无意义、PPL 接近词表大小正常；不证明模型质量、CPU/GPU 位级等价、正式规模吞吐或四卡 BF16。GPU 离线路径成功不意味着独立冷缓存下载或正式规模缓存可靠性已验收。
- 风险：HF 报过去 30 天 egress 较高，可能限速/阻断；本次下载成功。正式数据先核验版本/文件/许可/容量，分批下载；数据盘释放实例不保留，先归档脚本、日志、配置、manifest、审计及关键 checkpoint（按需）。
- 下一任务：B07-A.3.1 Corpus Selection，复核 B03 三组候选来源及历史参考映射；正式语料清单、BPE 字符预算、Token 预算仍未冻结。随后分批下载、划分与审计、正式 BPE/Dataset、Cloud Readiness、四卡 B07-B；B08 仍 No-Go。

## 3. 后续追加模板

```markdown
### YYYY-MM-DD — 阶段 / 任务名
- 基准源码 / commit：
- 问题与目标：
- 候选方案与最终决策（原因）：
- 新增 / 修改 / 删除文件：
- 实际运行命令与环境：
- 测试输出及证据位置（通过 / 失败 / 跳过 / 未运行）：
- 已知限制及遗留事项 ID：
- 交付及用户合并状态：
- 下一任务：
```

不要在回填记录中伪造尚未获得的终端日志。修正旧结论时追加说明并保留旧证据。
