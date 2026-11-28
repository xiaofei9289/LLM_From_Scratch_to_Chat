# C01–C07 一键技术验收（C08 前）

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 更新：** EXP001 B08/B09 自动评估、C01–C07 技术验收及 C08 正式 SFT 18262/18262 已完成；操作者已批准 C08，原 B09 归档中的 `HUMAN_GATE_PENDING` 与未填写的盲评表保持原样，不补造 G3 评分或阈值。C09/D06 尚待正式评估；EXP002/003 独立授权。以下原记录、命令与待办仅为当时历史状态，当前行动见 [路线图](../Project_Roadmap.md)、[待验收清单](../Pending_Verification.md) 及 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。


> **当前状态（2026-11-27，以最新证据为准）：** EXP001 B08 已完成，B09 自动评估与最终权重独立备份回验有归档；B09 人工质量门槛尚未通过。Phase C D++ 已完成 macOS/Linux CPU 及真实 EXP001 双 GPU 短程技术验收，状态 `C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING`。建议阶段性冻结核心实现，C08 正式 SFT 未授权；EXP002/003 不继承本次验收。以下旧状态、待办和提交记录保留为历史快照。详见最新验收记录与 Phase C 一键验收笔记。

基准：`LLM_From_Scratch_to_Chat_20261127_221030.zip`（快照记录 commit `756bdb6c4293e41826212f64c469bf3ebd9e9b5c`，含未提交的 B09 evidence）。对比原 D++ 候选包，Step00–07、Test、Experiment_Settings 与 pyproject.toml 中现有文件内容未见变化。新增 `Workflows/Phase_C_SFT/__init__.py` 与 `workflow01_verify_before_c08.py`，本说明放在 `Development_Notes/Phase_C_SFT/C01_C07_pre_c08_verification.md`。不覆盖既有核心模块、配置、数据或 Base Checkpoint，不进入正式 C08。命令在 MacBook/Linux 项目根目录运行（Python 3.12+、uv）。使用 `python3 -m` 启动工作流；内部子进程使用 `uv run --no-sync python -m`，项目根目录由 `parents[2]` 定位。已有 `pyproject.toml` 的 `Workflows*` 包发现规则足够，无需修改依赖或锁文件。

## 历史项目状态（221030 快照内记录）

- MacBook D++ 合并验证：Phase C 11 passed；全量 288 passed、2 skipped（见 Pending_Verification.md 末尾及 Project_Roadmap.md 最新记录）。本工作流仍重跑，以生成同一次验收证据。
- B09 归档 `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar`：`B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；EXP001 最终 10705 steps、701562880 tokens、Val Loss 2.32110497、PPL 10.18692438。最终 checkpoint SHA256 `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4`；归档含 `EXP001_FINAL_BACKUP_READBACK_PASS` 凭证，未在本次独立访问远程验证。B09 人工质量审核仍待完成，SFT 未授权。

## 阶段编号与证据口径

以 [C01–C07 实现笔记](C01_C07_sft_implementation.md) 为准：C01 Conversation/Template；C02 离线数据；C03 Dataset/DataLoader；C04 Global Token Mean；C05 Training Loop；C06 初始化、保存、恢复；C07 验证与交付。环境和回归测试是共同前置检查。为保持原有脚本报告兼容，日志仍使用历史执行批次前缀（例如 C01_SFT_tests、C02_C05_tiny_end_to_end、C06_real_assets、C07_DDP_*），不代表重新编号。local/full 状态字符串也保留旧口径；local 模式包含部分 C06/C07 CPU 功能测试，但真实 Base 与 GPU 验收待执行。

## 本地模式

```bash
python3 -m Workflows.Phase_C_SFT.workflow01_verify_before_c08 --mode local
```

检查 uv lock、同步环境、uv pip check、11 项以上 SFT 测试且不允许跳过、全项目 CPU 回归（仅允许原 Phase B 明确的平台相关 skip）、真实 ByteLevelBPETokenizer 接口、合成 Tiny Model 数据准备与 Mask 对齐、120 步过拟合、Chat/Streaming 一致性。CPU 测试子进程隐藏 CUDA，避免 CPU 验收混入 GPU 随机状态；GPU 在完整模式独立运行。正常终点 `LOCAL_PASS_C06_C07_PENDING`。

## 完整模式（目标 Linux GPU）

使用实际 EXP001 最终 Base Checkpoint 和绑定词表；以下路径是示例，必须替换。可先使用脚本生成的合成对话测试数据，不需要下载正式 SFT 数据。

```bash
python3 -m Workflows.Phase_C_SFT.workflow01_verify_before_c08 --mode full \
  --base-checkpoint /path/to/final_checkpoint.pt \
  --tokenizer /path/to/tokenizer.json \
  --synthetic-pilot \
  --gpus 2 --precision bf16 --compile-model
```

若使用真实小规模 pilot 对话，删除 `--synthetic-pilot`，增加 `--train-jsonl /path/to/train.jsonl --val-jsonl /path/to/val.jsonl`。每行格式 `{"messages":[{"role":"user","content":"问题"},{"role":"assistant","content":"回答"}]}`。两个文件不可重叠，pilot 不允许重复或超长过滤，建议少量样本而非整个正式语料。默认验证 Base 最终 step=10705 及 EXP001 16 层/768/8Q/2KV/2048 FFN/6400 vocab/512 context；如经最终训练记录确认实际步数不同，才调整 `--expected-base-step`。保持原权重和词表只读。允许在 B08 产物身份确认后进行仅技术用途的真实 Base pilot；B09 人工质量审核仍是正式 C08 门槛。正式训练前须将实际输入 Base Checkpoint SHA256 与上述 B09 最终身份核对；脚本当前记录实际 SHA256 并回验，未硬编码上述期望值。

完整模式在本地检查之外，核对真实 parent/Tokenizer SHA、数据 Manifest、目标 CUDA/NCCL 与 BF16 能力，先单 GPU FP32 两步，再目标 GPU Native DDP 四步连续、四步重复、两步暂停后续训至四步。默认 DDP BF16，microbatch 1、accumulation 2，`--compile-model` 显式启用；若计划使用不同批量，传 `--micro-batch-size`、`--accumulation`。比较两组最终权重、AdamW、RNG、身份、训练/验证指标（浮点 rtol 1e-4/atol 1e-5，整数/RNG 严格相等，排除耗时/吞吐等非确定性指标）。再执行 Assistant Loss/PPL、固定 prompts 生成、真实 checkpoint 的 streaming 对比及输入资产回验。验收仅针对实际执行的短程配置，不自动外推到正式训练的稳定性、吞吐、显存预算或模型能力。需预留至少 8 GiB 空闲磁盘及充足 CPU RAM（比较时读入两个完整 checkpoint），实际需求取决于环境与编译缓存。默认只保留每个短程训练最后 checkpoint，整个证据目录不会自动删除。未执行额外 GPU 大 batch 梯度等价专项或长期压力测试。

正常终点 `C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING`，仍不授权正式训练。任何执行失败或意外 skip 停止，返回非零；`FAILED` 查看对应日志。缺少基础路径等前置参数错误会直接退出。每次运行创建新的证据目录；默认 `Verification_Evidence/C_PreC08/<UTC timestamp>/`。包含 `report.json`、逐阶段日志、JUnit XML、skip 清单、tiny_result、pilot 数据身份、配置、checkpoint、CSV、评估输出。可用 `--output-root` 将证据写到另一个磁盘。

## C08 人工门槛

核对 B08 最终产物及既有独立备份凭证；完成 B09 人工质量审核（自动评估已有归档）；正式 SFT 语料来源/许可/质量与 train-val 分割；检查 pilot 输出质量、实际显存/吞吐，冻结正式 GPU 配置与训练预算；人工授权。脚本始终 `formal_training_authorized=false`，不自动启动 C08，也不使用合成语料替代正式数据审计。

## 历史脚本交付实测边界

已实际解压 D++ 完整候选包核对接口；脚本通过 Python 语法检查；在 CPU PyTorch 2.10 环境借用项目原有 ByteTokenizer 测试替身（非真实 tiktoken）运行 tiny 工作流，训练集 Loss 5.572168 → 0.002326，精确生成两个训练答案且 streaming 一致；另用 CPU 合成数据跑 4 步连续与 2+2 步续训，比较器在零容差下通过模型、优化器、RNG、身份及关键 CSV 指标比较。当前容器没有 tiktoken、pyarrow、实际 EXP001 最终权重及 CUDA，因此未执行整份脚本的 uv 同步/全量回归/真实 tokenizer/GPU 分支，须以目标机 report 为准。没有修改既有项目源码。

## 221030 目录适配验证

此次仅调整工作流路径、根目录定位、模块式子进程入口和文档；训练与验收算法及状态字符串不变。适配版在解压的 221030 源码目录完成语法检查和模块 `--help` 烟测；未运行整套验收，不声称 C01–C07 已通过。

## 2026-11-27 — 当前完整技术验收结果

### B08/B09 前置状态（221030 内的归档）

- `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内含 B09_report.md、native_validation.json、final_checkpoint_backup_receipt.json。记录 EXP001 10705 steps、701562880 tokens、最终 Val Loss 2.3211049747467043 / PPL 10.186924383593347；native validation replay 2.321105341911316 / 10.186928123872168；最终权重备份凭证 `EXP001_FINAL_BACKUP_READBACK_PASS`，本次没有访问远端重新回验。
- B09 状态 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；blind_review.csv 仍需人工评审，不能把自动诊断或合成 SFT pilot 当作质量门槛。不同 tokenizer 的 PPL 不直接比较。正式 SFT 仍未授权。
### 实测验收记录（2026-11-27）

| 项目 | MacBook local | Linux local | Linux full |
|---|---|---|---|
| Python | 3.12.13 | 3.12.13 | 3.12.13 |
| SFT 专项 | 11 passed / 5.22s | 11 passed / 11.10s | 11 passed / 11.06s |
| 全量 CPU 回归 | 288 passed, 2 skipped / 49.44s | 288 passed, 2 skipped | 288 passed, 2 skipped, 2 warnings / 94.85s |
| Tiny 120 steps | 5.572168 → 0.002326 | 5.572169 → 0.002326 | 5.572169 → 0.002326 |
| 状态 | LOCAL_PASS_C06_C07_PENDING | LOCAL_PASS_C06_C07_PENDING | C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING |

11 项专项包括真实 tiktoken、模板/Mask、全局梯度、CPU Gloo 与 resume、Chat/Streaming；全量 290 项中的 2 skip 为 CPU 回归主动屏蔽 CUDA 后的 Phase B CUDA 测试，不能记为通过，也不表示 CUDA 故障。专项 11 项已经包含在全量测试中，不叠加计数。

Linux 使用现有统一环境 `/root/rivermind-data/venvs/llm_from_scratch_to_chat`，项目 `/root/LLM_From_Scratch_to_Chat`，Python 3.12.13、PyTorch 2.15.0+cu132、Driver 580.119.02、双 RTX4090（每卡可见 49140 MiB），CUDA=True、GPU count=2、BF16=True。启动前数据盘剩余 72G。第一次 local 的 `uv pip check` 误查 `/opt/conda`；用户补跑显式 `--python` 检查 62 包 PASS，full 激活项目环境后同样正确检查 62 包 PASS；lock 64 packages，sync 62 packages checked。无需按 Pretraining/SFT 分建虚拟环境。

### 真实 EXP001 Pilot 及可复现性

- Base step 10705，SHA256 `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4`，用户终端 `sha256sum -c` 返回 OK；真实资产检查与结束回验通过。Tokenizer SHA256 `f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3`；SFT pilot dataset SHA256 `0a1f0e47aecb163b202a0811ca46b97fd49a385237cd91f33cea088b392d2895`。
- Pilot 使用合成对话；单卡 FP32 两步，双卡 BF16 Native DDP 三组四步（连续、重复、暂停2+恢复2）。按交付脚本生成配置：deterministic=True、FP32 梯度通信、AdamW、seed42、LR 1e-4、warmup0、eval/checkpoint interval=2；此前建议命令显式 compile、microbatch1、accumulation2、DP2/global batch4。实际 full 命令在粘贴中省略了中间参数，compile/批量等最终取值须由 `report.json` 与 `pilot.yaml` 核对，不把建议配置冒充实测配置。Triton 编译相关 warning 已出现。

| 指标 | 单卡 FP32 | 双卡 BF16（A/B/C 同日志值） |
|---|---:|---:|
| Step 1 train loss | 10.4822 | 8.7230 |
| Step 2 train loss | 5.5033 | 3.4968 |
| Step 3 train loss | — | 1.9477 |
| Step 4 train loss | — | 0.5792 |
| Step 2 val loss | 4.674016805795523 | 6.129206859148466 |
| Step 2 val PPL | 107.1271884658645 | 459.07190756333574 |
| Step 4 val loss | — | 3.605299867116488 |
| Step 4 val PPL | — | 36.79271512859712 |

双卡每步日志监督 token=15。A vs B 与 A vs C 均 `CHECKPOINT_AND_METRICS_PASS`，浮点 rtol=1e-4、atol=1e-5；交付比较器对 model/optimizers、关键训练及验证 CSV 指标比较，对任务身份、RNG、拓扑、数据身份及配置（排除输出目录）零容差比较。只证明本次配置和短程容差一致性，非 bitwise 或跨硬件保证。

独立 FP32 Assistant 评估：step4 loss=3.604724177947411，PPL=36.771540056711245；pilot checkpoint SHA256 `b908d0a0b069115125ea7e3907c55b9fc7a29102f68077f878d8b532a3cecc49`，模板 `messages_v1_system_into_user_assistant_end`。固定 prompts 生成 2 条，真实权重 streaming/接口与原始资产回验返回 `REAL_EVAL_AND_CHAT_INTERFACE_PASS (quality requires human review)`。不宣称生成内容正确、真实多轮质量合格或正式 SFT 已完成。

### Warning 与复验策略

- CPU DataLoader 的 fork 多线程警告：本次正常结束，记录，不为消除 warning 重构。
- DDP `broadcast_buffers` 弃用：保留当前已验收语义；将来迁移需核对初始化同步差异并回归。
- Triton 3.9 `TRITON_DEFAULT_FP_FUSION` 未设置时默认 ENABLED；建议正式配置明确记录或设置为 1 后复验，不能把尚未设置的变量写成实测值。
- 不重复已通过的同版本 CPU/GPU 技术验收；源码、依赖、硬件拓扑、正式性能配置有实质变化时按影响范围复验。
### 证据与归档边界

- 维护源码基准：`LLM_From_Scratch_to_Chat_20261127_221030.zip`，SHA256 `99ecf008c3416c69853de067b4ff0fe51888a2bfec9bf3006687e4adeb3f3a9a`；随后合并 `C01_C07_workflow_221030_patch.zip`，用户已执行模块入口。尚无包含后续笔记与脚本的完整新快照或新 Git commit，不编造发布身份。
- MacBook：`Verification_Evidence/C_PreC08/20261127T141818_827379Z/report.json`。
- Linux local：`/root/LLM_From_Scratch_to_Chat/Verification_Evidence/C_PreC08/20261127T142458_787278Z/report.json`。
- Linux full：`/root/rivermind-data/sft_verification/C_PreC08/20261127T143411_077434Z/report.json`，同目录保存阶段日志、JUnit XML、tiny、real/assets、pilot.yaml、训练 CSV、checkpoint、assistant_eval.json 和 chat_generation.json 等。验收脚本最终状态已从用户终端日志确认；原始报告、配置、Checkpoint、生成内容尚未独立取得并复核，证据包下载和独立归档未确认。
- 本次文档更新不执行新训练、不修改冻结 B0614 发布、模型资产、历史验收报告或任何 Python/YAML；仅基于已上传的 221030 归档、工作流补丁源码与用户终端日志整理。
### 云端实际路径与复验命令

如需在相同环境复验（当前不要求重复已通过的运行）：

```bash
cd /root/LLM_From_Scratch_to_Chat
export UV_PROJECT_ENVIRONMENT=/root/rivermind-data/venvs/llm_from_scratch_to_chat
export PATH="$HOME/.local/bin:$PATH"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export CUDA_VISIBLE_DEVICES=0,1
BASE=/root/rivermind-data
CKPT="$BASE/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt"
TOKENIZER="$BASE/b08_exp001/results/run_tokenizer.json"
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
printf '%s  %s\n' '94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4' "$CKPT" | sha256sum -c -
# 仅在上述检查通过后运行；此为建议复验配置，须先核对实际 pilot.yaml。
python -m Workflows.Phase_C_SFT.workflow01_verify_before_c08 \
  --mode full --base-checkpoint "$CKPT" --tokenizer "$TOKENIZER" \
  --expected-base-step 10705 --synthetic-pilot --gpus 2 --precision bf16 \
  --compile-model --micro-batch-size 1 --accumulation 2 \
  --output-root "$BASE/sft_verification/C_PreC08"
```

### 待执行：收集轻量验收证据

```bash
EVIDENCE=/root/rivermind-data/sft_verification/C_PreC08/20261127T143411_077434Z
ARCHIVE=/root/rivermind-data/C01_C07_GPU_PASS_evidence.tar.gz
tar --exclude='*.pt' --exclude='*.bin' -czf "$ARCHIVE" \
  -C "$(dirname "$EVIDENCE")" "$(basename "$EVIDENCE")"
sha256sum "$ARCHIVE"
ls -lh "$ARCHIVE"
```

下载至 MacBook 的 `Verification_Evidence/C_PreC08/` 并核对 SHA256；该轻量包不含训练权重及二进制数据，不是可恢复备份。保留云端原目录和 checkpoint，必要时独立备份完整产物。本命令尚未确认执行。

### C08 前 Go / No-Go 清单（历史）

- [x] D++ 合并、锁定环境、真实 tokenizer、CPU 专项/回归与 Tiny Overfit（macOS/Linux）。
- [x] EXP001 parent 身份校验、单 GPU FP32、双 GPU BF16 短程 DDP、Repeat/Resume 比较、Assistant 评估、Chat/Streaming 接口（终端日志 PASS）。
- [ ] 归档本次原始报告/配置/日志/生成结果及必要 checkpoint，记录 SHA256，复核实际配置、源码身份及比较证据；完成维护侧阶段性源码冻结及 Git 记录。
- [ ] 完成 B09 盲评和人工 Base 质量确认（既有 B08 最终备份凭证已记录，不误列为完全缺失）。
- [ ] 正式 SFT 语料选型、固定来源/revision、许可证、语言与任务分布、训练/验证划分与污染审计、实际 Token/Mask/Padding 统计；评估大语料 RAM 与长样本过滤。
- [ ] 使用正式数据/目标配置作规模 Pilot，确认显存、吞吐、长程稳定性与预算；确认 LR、batch、steps/epochs、评估与 checkpoint 策略，冻结数据/配置/运行身份。若变更精度、compile、通信或拓扑，重新验收相关数值正确性与恢复。
- [ ] 审查生成质量、明确训练目标、人工签署 C08 授权；正式 SFT 尚未启动，`formal_training_authorized=false`（脚本设计）。
- [ ] C08 完整正式训练与产物独立备份，C09 正式模型评估（后续建议编号）；Phase D 正式 Chat 验收、Phase E 综合评价、Phase F 部署按路线推进。

**决策：技术验收 PASS；进入语料设计/准备 GO；启动正式 C08 NO-GO。** EXP002/003 独立验收，不继承 EXP001 训练许可。本次短程合成数据指标不作为正式训练质量或吞吐结论。
