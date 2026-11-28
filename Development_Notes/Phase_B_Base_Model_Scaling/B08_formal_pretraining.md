# B08 — EXP001 Formal Pretraining（正式预训练实施）

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 更新：** EXP001 B08/B09 自动评估、C01–C07 技术验收及 C08 正式 SFT 18262/18262 已完成；操作者已批准 C08，原 B09 归档中的 `HUMAN_GATE_PENDING` 与未填写的盲评表保持原样，不补造 G3 评分或阈值。C09/D06 尚待正式评估；EXP002/003 独立授权。以下原记录、命令与待办仅为当时历史状态，当前行动见 [路线图](../Project_Roadmap.md)、[待验收清单](../Pending_Verification.md) 及 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。


> **当前状态（2026-11-27，以最新证据为准）：** EXP001 B08 已完成，B09 自动评估与最终权重独立备份回验有归档；B09 人工质量门槛尚未通过。Phase C D++ 已完成 macOS/Linux CPU 及真实 EXP001 双 GPU 短程技术验收，状态 `C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING`。建议阶段性冻结核心实现，C08 正式 SFT 未授权；EXP002/003 不继承本次验收。以下旧状态、待办和提交记录保留为历史快照。详见最新验收记录与 Phase C 一键验收笔记。

> **下列旧状态说明为历史记录，不是当前执行门槛。**

> **2026-11-27 最新补充（D++ 候选交付）：** 用户报告 EXP001 正式预训练已完成；此前 RUNNING/Step10 是历史最后日志。B08 最终产物、备份、B09 质量评估和人工确认仍待证据。Phase C/D 最小代码候选已交付，非正式 SFT 授权；EXP002/003 仍需独立验收。

> **当前状态（2026-11-27）：** EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

## 目标与边界

B06.14 在真实双 RTX 4090 环境中 `strict_repeat=PASS`、`strict_resume=PASS`。B08 从随机初始化训练自己的 104M Base Model；不是从 Pilot checkpoint 继续，也不是加载 MiniMind 权重。采用 System-level Benchmark，不宣称复现参考模型的原始训练配方。EXP001 完成 B09 后再进入 EXP002，随后 EXP003。

## 已验收候选与训练预算

| 项目 | 值 |
|---|---|
| 发布 | B0614_e79e352a247664b6 |
| Candidate SHA256 | dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710 |
| 数据清单 | 333项，62,157,003,149 bytes（57.89 GiB），覆盖三组数据 |
| 模型 | 104,030,976 params，16层，768 hidden，8 Q heads，2 KV heads，FFN 2048，SwiGLU，vocab 6400 |
| GPU | 2×RTX4090 48GB；Native DDP |
| Runtime | BF16 AMP，deterministic true，compile true，TF32 禁用；无显式 Flash/GQA/Fused AdamW 优化 |
| Batch | micro 16 × accum 4 × DP 2 = global 128 sequences |
| Context | 512 |
| Tokens/step | 65,536 |
| Budget | 701,562,880 tokens，10,705 steps，约2个有效训练语料 epoch |
| LR | Muon、AdamW 均 3e-4，warmup 5%（535步），min_lr_ratio 0.1 |
| Seed | 42 |
| 数据读取 | num_workers=0，Validation 启用 |
| 性能 | 稳态短程 Pilot 144,964.54 tokens/s；净训练估算1.3443h、5.38元（4元/h），不含编译、评估、保存、失败重算 |

正式 YAML 中 `max_steps: null`、`warmup_steps: null` 是有意设计；原有 config_loader 根据预算解析，不要把解析后的数值写回原 YAML。保留原始候选哈希。

## 训练监控与保存

不额外新增框架，复用 TrainingMonitor、Evaluator、Checkpoint。按 log_interval=10 记录训练指标，并保留实现规定的边界记录，每500步验证（最多50 batches，batch 16，即最多800个长度512的样本，不是整个验证集），每1000步保存 checkpoint，最后一步同时评估和保存，保留最近3份。正常完成时预计保留9000、10000、10705三个 checkpoint；只有最后一个代表完整预算。验证集与训练集分开，Validation PPL = exp(mean token loss)。记录 LR、gradient norm、tokens_seen、tokens/s、step time、peak memory 等。NaN/Inf 或异常退出应先排查，不自动调整超参或跳过步骤。实际账单需按平台租用时长，不以净训练估算代替。

## 门禁及恢复

PREPARED_NOT_AUTHORIZED → 独立 Quark 归档上传及全分卷回验成功 → 用户明确接受归档级备份凭证 → AUTHORIZED_BY_OPERATOR → 正式训练。原始 Workflow11 报告和备份报告保持不变。工具不将归档凭证伪装成原生 `verify-data` 凭证。训练之前确认备份 worker 完成且 GPU 空闲，减少 I/O 对性能的影响。

恢复使用同一 run ID、同一 YAML、同一数据、软件环境及 GPU 拓扑，加载最新 checkpoint（包含模型、优化器、RNG 等状态），依赖项目原有 strict resume 校验。已完成的 Pilot 严格续训证据不意味着所有未来硬件与长程训练都能逐位相同。

## B09 评估设计（准备，不在训练前执行）

1. 质量：收集最终 Training Loss、固定验证子集 Loss/PPL、随步数变化曲线；B09 再用完整保留评估集进行独立评估，不以 Pilot Loss 或短程评估替代最终质量。
2. 推理：加载最后 checkpoint 和同版本 Tokenizer，固定 prompt 与生成参数测试（greedy 和固定 seed 的采样）；记录中文、英文、续写等任务。Base Model 不按指令微调模型标准评价。
3. 对照：与选定 MiniMind2 104M Base 的已核实权重、版本、评估配置比较。各自 Tokenizer 不同导致 token-level PPL 不可直接作跨模型质量排名；使用同一去污染的文本/任务集，报告统一的任务指标，必要时用 bytes-normalized NLL/BPB 且公开其计算口径。统一 prompt、评估上下文限制、样本数、采样策略，保留原始输出。未锁定参考权重的实际 commit 和训练 token 量不能宣称严格同预算复现。当前不自动下载参考权重或运行 B09。
4. 系统效率：记录稳定吞吐、实际 wall time、显存、成本与硬件/精度/训练配方；报告测量范围，不把独立 Pilot 与正式训练混为一谈。
5. 产物：最终 checkpoint、Tokenizer、resolved config、experiment manifest、训练 CSV、生成结果、参考版本和数据/评估身份清单长期保存至独立存储；通过 B09 后才进入下一组实验。

## 当前状态

历史准备阶段已结束。EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式训练 RUNNING（最后已提供的状态为 Step 10/10705）；EXP002/003 尚未单独验收放行。 此文档独立于已验收源码，勿覆盖云端冻结源码或发布包。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史状态）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

### B08 准备、正式授权与启动

- 正式发布基准保持 `LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`，云端部署 `source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`；候选 YAML SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710` 不变。B08 外部工具 `/root/rivermind-data/B08_EXP001.py`，虚拟环境 `/root/rivermind-data/venvs/llm_from_scratch_to_chat`，运行目录标识 `EXP001_B0614_formal_001`。
- `prepare` 已返回 `PREPARED_NOT_AUTHORIZED`；生成 `b08_exp001/resolved_plan.json`、`EXP001_formal_frozen.yaml`、`preparation.json`。
- `authorize --accept-archive-backup` 复核冻结源数据 SHA256、备份凭证及准备计划，返回 `AUTHORIZED_BY_OPERATOR — training has NOT started`。授权只覆盖 EXP001；历史 `preparation.json` 和 GPU-only 报告不覆盖。
- `start` 返回 `Target runtime identity PASS`、worker PID 35391，日志 `/root/rivermind-data/b08_exp001/train_20261127T112406251638Z.log`。日志名时间为 UTC 2026-11-27 11:24:06（UTC+8 19:24:06），不将其冒充独立计时测量。
- 首次 `status`：`preparation.json: PREPARED_NOT_AUTHORIZED`（历史准备状态）；备份 `ARCHIVE_READBACK_PASS`；授权 `AUTHORIZED_BY_OPERATOR`；训练 `RUNNING`；worker 存活；Step 10/10705 (0.09%)，loss 8.918522834777832，tokens/s 148564.03690032466，已处理 655,360 tokens；`Latest checkpoint: (0, None)`（尚未达到 1000 步）。尚无正式 Validation 结果、最终 checkpoint、长程稳定性或模型质量结论。
- 配置保持 104,030,976 参数，16层/768 hidden/8 Q/2 KV/FFN2048/SwiGLU/vocab6400；BF16 AMP + Native DDP + deterministic + compile，双 RTX4090，micro16×accum4×DP2 = global128，context512，seed42，Muon+AdamW，LR 3e-4，warmup535；10705 steps、701562880 tokens。初期窗口吞吐不是完整训练平均值。按已验收稳态 Pilot 144964.54 tokens/s 估算净训练 1.3443h、5.38元（4元/h），不含评估、保存、编译等；正式成本待实际 wall time 与账单。

### 独立数据备份及故障恢复

- 冻结资产：333 项，62,157,003,149 bytes（57.89 GiB），inventory SHA256 `0f741fe7ecf9a836a27b2d6498f92a784f326efdfe605962ce9ac7b26d069129`，覆盖 EXP001/002/003。源数据留在 `/root/rivermind-data/llm_experiments`。
- 通过 OpenList 挂载 Quark，云端直传至 `/QuarkBackup/LLM_From_Scratch_to_Chat/formal_v002_backup_openlist`。不经 MacBook 转存；本地 TAR 对原始 333 项逐项校验，分为 63 个数据分卷（part000–062），另有 inventory、archive manifest，共 65 项。每项远端流式下载并计算 SHA256；不使用仅大小校验或抽样替代。全量上传与全量回验名义数据传输量约 115.78 GiB，未计重试及协议开销；不是实际计费流量。
- V1 单路上传/回验，先成功上传两份元数据及 part000。V2 默认 4 upload + 2 readback；首次复用 3/65，暂停时 11/65、8.38 GiB 已验证，日志有效吞吐 4.35 MB/s。SIGTERM 安全暂停，排空在途任务后保存进度，未强杀。
- 8 upload + 2 readback 试验：总带宽收益有限；阶段有效吞吐曾约 4.72–4.85 MB/s，但 6 个分卷 part042–047 出现 `PUT uncertain` 后 `ApiError`，OpenList 日志相应多条 PUT 在 30m0s 结束。重点怀疑超时和共享带宽，并不能确定是 Python、OpenList 还是上游接口单独造成。完成在途 part049/050 后 `FAIL: Transfer failed; verified progress preserved`，47/65、41.91 GiB 保留。
- 修复：停止旧任务后将云端外部 V2 脚本第147行 HTTPConnection `timeout=1800` 改为 `timeout=3600`，保留 `.py.bak`，py_compile 无报错；恢复 4 upload + 2 readback，PID 33039。复用已有归档与 47/65 进度，失败的六卷全部补传并 SHA256 PASS。两个参数同时调整，不能归因于单一参数。
- 最终日志 `PROGRESS 65/65 | 57.89/57.89 GiB verified | effective 4.31 MB/s | ETA 0.00h | uploaded 15.98 GiB, read back 15.98 GiB`；`ARCHIVE_READBACK_PASS`。最后一轮有效吞吐为该轮日志口径，不是整次备份平均速度。未测完整灾难恢复耗时，不宣称已从网盘重建整个原始目录。
- 凭证：`/root/rivermind-data/independent_backup_staging/quark_openlist_v002/quark_archive_backup_receipt.json`，同目录 `run_status.json`、`migration_inventory.json`、`archive_manifest.json`、`readback_progress.json`、`backup.log` 应保留。该凭证是独立归档回验证据，而非 Workflow11 原生 unpacked verify-data receipt；人工授权须明确接受。不得释放实例直至训练产物另行安全保存。

## 实际运行证据与监控命令

以下云端命令只读，不影响训练；`collect` 仅在 `training_status.json=COMPLETED` 且最终 checkpoint 存在时执行。

```bash
cd /root/rivermind-data
PY=/root/rivermind-data/venvs/llm_from_scratch_to_chat/bin/python
"$PY" B08_EXP001.py status
# 单独终端实时日志；Ctrl+C 只退出 tail
# tail -f /root/rivermind-data/b08_exp001/train_20261127T112406251638Z.log
# watch -n 2 nvidia-smi
```

训练 CSV（按 B08 工具常量核实）为 `/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/training_metrics.csv`。`TrainingMonitor` 实际字段：`step,event,session_start_step,tokens_seen,train_loss,grad_norm,adamw_lr,muon_lr,val_loss,perplexity,window_steps,step_time_s,tokens_per_s,peak_allocated_bytes,peak_reserved_bytes,session_train_s,session_wall_s`。只读 CSV 时注意可能遇到最后一行正在写入。区分 `train`、`eval`、`summary` 事件；Loss、PPL、LR、grad norm、吞吐、显存均按相应事件绘制，PPL = exp(mean token loss)，不跨不同 tokenizer 直接排序。监控峰值显存是会话截至采样的峰值（DDP 聚合 max），不是实时每卡显存。

可在 MacBook 获取 CSV 快照，不改变云端训练环境：

```bash
scp -P 30171 root@hz01-ssh.gpuhome.cc:/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/training_metrics.csv "$HOME/Downloads/EXP001_training_metrics.csv"
```

至少记录首次 Validation、首次 checkpoint、中间若干步（如3000/5000）、最终步的实际结果；有限 loss、下降趋势、稳定吞吐及正常 GPU 参与、按计划保存 checkpoint 是健康信号而非质量保证。不将示意图或 Pilot 数据写成正式训练曲线。仅在训练真实中断且进程退出后使用 `resume`（同 run/配置/数据/运行策略）；不要重新 `start` 覆盖现有 run。训练结束后执行：

```bash
cd /root/rivermind-data
/root/rivermind-data/venvs/llm_from_scratch_to_chat/bin/python B08_EXP001.py collect
```

预期 `B08_TRAINING_ARTIFACTS_COLLECTED_B09_PENDING`；结果 `b08_exp001/results/B08_result.json`。collect 会检查完整预算、manifest 身份、最终 eval 和有限指标，复制轻量证据，原地哈希 checkpoint，不自动备份最终模型。B09 与最终模型独立备份仍需完成。

### 当前验收清单（以最后提供的终端状态为准）

- [x] 三组冻结 Tokenizer / Dataset / 语料准备及 333 项独立归档备份、SHA256 全量回验。
- [x] EXP001 B06.14 原容差 strict_repeat / strict_resume GPU 技术验收（短程）。
- [x] EXP001 正式候选冻结、归档凭证人工接受、正式授权及启动身份检查。
- [x] EXP001 首次训练指标落盘（Step 10，有限 loss、吞吐非零）。
- [ ] Step 500 首次 Validation Loss/PPL；Step 1000 首次 checkpoint；记录真实曲线、两卡利用率、LR、gradient norm、吞吐、显存及异常。
- [ ] EXP001 10705 steps / 701562880 tokens，末步 validation + checkpoint；worker `COMPLETED`、manifest `completed`，最终 `collect` 成功。
- [ ] 最终 checkpoint、Tokenizer、resolved config、manifest、CSV、日志、授权及备份证据独立持久化；检查恢复能力。旧备份仅覆盖冻结数据，不覆盖训练后权重。
- [ ] B09：固定评估文本/任务、参考权重及版本、生成协议、完整评估与系统效率报告；不同 tokenizer 的 token-level PPL 不直接比较；最终质量尚未验收。
- [ ] 用户确认 EXP001 结果后，EXP002 单独进行目标 GPU/配置/严格重复与续训验收、冻结、授权、训练及评估，随后 EXP003。不得继承 EXP001 授权。

## 2026-11-27 — 最新用户报告

EXP001 正式预训练已完成。此状态来自用户，不是本次独立云端验收；最后 Step10/10705 是历史证据，不能据此推定当前仍运行。待提交最终 checkpoint、训练日志、最终验证指标、产物收集报告及独立权重备份回验；B09 质量评估及后续实验人工授权仍待完成。

## 2026-11-27 — EXP001 最终产物与下游 SFT 技术验收（当前）

### B08/B09 前置状态（221030 内的归档）

- `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内含 B09_report.md、native_validation.json、final_checkpoint_backup_receipt.json。记录 EXP001 10705 steps、701562880 tokens、最终 Val Loss 2.3211049747467043 / PPL 10.186924383593347；native validation replay 2.321105341911316 / 10.186928123872168；最终权重备份凭证 `EXP001_FINAL_BACKUP_READBACK_PASS`，本次没有访问远端重新回验。
- B09 状态 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；blind_review.csv 仍需人工评审，不能把自动诊断或合成 SFT pilot 当作质量门槛。不同 tokenizer 的 PPL 不直接比较。正式 SFT 仍未授权。
云端 SFT pilot 已使用同一最终 Checkpoint 并校验 SHA256，单卡/双卡技术验收通过；不修改 B08 冻结产物与配置。B09 人工质量审核、C08 正式语料/配置及授权尚待完成；EXP002/003 仍按独立验收推进。详见 [Phase C 验收](../Phase_C_SFT/C01_C07_pre_c08_verification.md)。
