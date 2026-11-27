# 当前入口 — B06.14 Training Reproducibility（2026-11-27）

以下新入口优先于历史记录。基于 130423 源码快照增加确定性计算运行时支持。MacBook 更新、完整回归、发布后，Linux 新发布目录执行 Workflow11。原始冻结实验模板及数据清单不变；默认验收选项 `deterministic: true`，生成的候选 YAML 保存 `training.deterministic: true`。正式训练与续训从新进程使用该候选，统一调用项目内 Runtime，不再使用旧外部注入脚本。

```bash
# 当前双卡 EXP001；固定已诊断 Micro Batch 16，Global Batch 不变。
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness run \
  --experiment EXP001 --gpu-only --fixed-micro-batch 16 \
  --data-root /root/rivermind-data/llm_experiments \
  --world-size 2 --hourly-price 4 --currency CNY \
  --output-dir /root/rivermind-data/readiness/det_native_001 \
  --formal-output-root /root/rivermind-data/experiments
```

`--gpu-only` 和备份凭证参数互斥。没有独立备份时成功报告 `GPU_PASS_BACKUP_REQUIRED`，`backup_verified=false`，正式训练仍 No-Go。已有实际独立备份时使用 `--backup-receipt <真实凭证> --confirm-independent-backup` 代替 `--gpu-only`；验收成功 `PASS_PENDING_MANUAL_FREEZE`，仍需人工核对。不要伪造凭证。当前默认验收在确定性模式下复测最多两个最快候选加基线，尝试未改变的严格比较、独立重复及暂停恢复、Loss 对照、显存余量和 Inference；失败不生成通过报告。新发布应在目标 GPU 重新验收，旧结果不自动继承。只在真实独立备份和人工冻结完成后才使用 `--confirm-formal`，不自动启动 B08。

详细理论见 [B06.14](Development_Notes/Phase_B_Base_Model_Scaling/B06_Training_System/B06_14_training_reproducibility.md)，配套补丁内有一键更新及部署操作说明。

---

## 历史文档（以下内容保留历史，旧入口已被上文取代）

# B07-B Single-Experiment Readiness（当前执行说明）

基准：MacBook `20261127_011502` 的 293 个源码文件，与 `002240_repaired` 发布清单内容一致。本轮仅调整验收编排、配置、测试及文档；Step00–05、Workflow00–10、正式实验原始 YAML、冻结 Evidence 与 `uv.lock` 不变。

当前路线：MacBook 唯一维护发布；Linux 云端验收训练；Windows 不再是前置门槛。EXP001 → 正式训练 → 模型质量及产物验收 → 用户确认后 EXP002 → 同样验收后 EXP003。只允许每次显式选择一个实验。EXP001 采用方案 A（系统级对比），保留自研 BPE、Packing、Muon+AdamW、Global Batch 128、Seed 42、Context 512、10705 steps、701562880 tokens 的候选计划。不会为了对齐 MiniMind2 修改训练语义。

## 当前入口

- 使用本轮配套 `01_apply_update.py`、`02_verify_local.py`、`04_publish_snapshot.py` 在 MacBook 更新、回归、发布。
- Linux 使用本轮 `03_cloud_readiness.sh backup/restore` 保存和校验全部 333 项冻结数据；即使只训练 EXP001，也保留全部数据资产。不要提前释放源实例。
- Linux 使用 `03_cloud_readiness.sh run PROJECT TARGET BACKUP_RECEIPT EXP001 2 NODE_HOURLY_PRICE CURRENCY NEW_OUTPUT_DIR FORMAL_OUTPUT_ROOT`。价格为整机每小时租金。
- `run` 必须显式指定 `--experiment EXP001|EXP002|EXP003`；不提供 ALL 模式。每个实验独立性能搜索及最多两个最终复测；默认候选 micro batch 为 2/4/8/16/32/64（过滤不能整除有效 Global Batch 的项）。只对当前实验生成 Pilot、候选 YAML 和估算。全量数据校验及公共回归仍保留。
- `PASS_PENDING_MANUAL_FREEZE` 仅表示报告中 `selected_experiment` 的验收通过，且 `formal_training_authorized` 仍为 false；必须核对该实验候选 YAML SHA256、源码/环境、硬件、成本、许可与评估协议后人工确认。不得用 EXP001 的报告授权 EXP002/003。下一实验的质量门槛由用户验收，不自动跳转。
- 具体命令见配套执行过程 Markdown。换 GPU/DP 或改变已验收配置后重新验收。

## 历史记录（以下旧三实验命令已失效，不作为当前入口）

# B07-B All-in-One Final Training Readiness

基准：`LLM_From_Scratch_to_Chat_20261126_232455(1).zip`，SHA256 `4e32bad7b66077dcf00e4c5ce2cc1d2c7a72505202149ec409350cdd1a52c949`。本交付仅更新编排/验证，不改变 Step00–05、模型、正式数据、原始证据或 uv.lock。使用新的输出目录，保留旧证据。B08 尚未授权。

## 1. MacBook 统一维护与本地测试

以 `20261127_002240` 为本轮 Cleanup 基准；已合入 Workflow02/11、验收 YAML、25 项专项测试，不重复旧补丁。MacBook 唯一修改端，Windows/Linux 同步同一发布版本，分别建立独立环境。数据和训练输出独立保存。

```bash
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv run --no-sync python -m pytest Test -q
```

优先使用配套 002240 执行包生成本地验收报告和冻结源码 ZIP。冻结 Evidence ZIP 必须随源码同步，保留原始字节。锁检查失败不在目标端更新锁文件。CPU 或 Windows 本地通过不意味着 GPU 通过。

## 2. 独立持久化备份（不要释放源实例）

最终 Evidence ZIP 已内置；Workflow11 固定核对原始 ZIP 与清单 SHA256。生成 rsync 文件列表（在源服务器项目根目录执行）：

```bash
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness list-files --output migration_files.txt
```

示例 Linux shell（替换下列路径和 SSH 目标；使用持久化存储，不是临时实例盘）：

```bash
SOURCE=/root/rivermind-data/llm_experiments
BACKUP=/mnt/persistent/llm_experiments
mkdir -p "$BACKUP"
rsync -a --partial --partial-dir=.rsync-partial --files-from=migration_files.txt "$SOURCE/" "$BACKUP/"
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness verify-data --data-root "$BACKUP" --receipt backup_receipt.json
```

同一条 rsync 命令可重复执行恢复中断；如校验失败且普通 rsync 未重传同尺寸文件，加 `--checksum` 重跑并用新 receipt 文件再次核验。无 `--delete`，不自动清理源文件。若备份在另一主机，把项目及清单复制过去，在实际备份主机运行 verify-data。另保存完整源码 ZIP、最终 Evidence ZIP 和 receipt。receipt 是当时校验记录，不证明存储目前仍在线；目标验收需要用户确认其独立且仍可恢复。源实例必须在持久化备份、目标节点恢复与校验成功后才考虑释放。

## 3. 目标 Linux GPU：一个命令集中验收

目标节点使用相同依赖锁。假设从持久化备份恢复数据（可与源不同路径，保留目录结构）；示例中的备份 SSH 主机与实际路径必须替换。若本机直接挂载备份，改为本地 rsync 路径即可。

```bash
TARGET=/mnt/llm_data/llm_experiments
mkdir -p "$TARGET"
rsync -a --partial --partial-dir=.rsync-partial --files-from=migration_files.txt backup-host:/mnt/persistent/llm_experiments/ "$TARGET/"
uv lock --check
uv sync --locked --inexact --extra hf --group dev
```

将 backup_receipt.json 复制到目标项目目录。配置正确的可见 GPU、确认互联拓扑（保存 `nvidia-smi` 和 `nvidia-smi topo -m` 输出），用 `--world-size` 指定实际目标 GPU 数量。`--hourly-price` 为整台节点每小时租金，非单卡；`--currency` 为币种。下面 4 卡、100 CNY/h 仅为命令示例，不是硬件选型或实际价格。

```bash
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness run \
  --data-root "$TARGET" \
  --backup-receipt backup_receipt.json --confirm-independent-backup \
  --world-size 4 --hourly-price 100 --currency CNY \
  --output-dir /mnt/llm_data/readiness/run001 \
  --formal-output-root /mnt/llm_data/experiments
```

不要使用 torchrun 启动 Workflow11 本身；它内部独立启动各 torchrun 子任务。不要在执行期间改变 Dataset、源码、环境或候选配置。建议使用 tmux 等终端会话保存工具。若中断或必要检查失败，报告为 FAIL 或 RUNNING（进程被强制终止时），不允许正式训练。修正根因后使用新 output-dir 重跑，不复用未验收的运行。Workflow11 并不是任务断点编排器；rsync 负责传输续传，Workflow04 负责实际训练续训。

自动完成：目标 333 文件逐项 SHA256、备份 receipt、环境检查、回归测试（CUDA 可选项分别验收）、微型 FP32/BF16 DDP 与 optimizer 语义、微型 BF16 resume、迁移后的真实数据身份/模型预算、有限 micro batch 和性能组合测试、SDPA profiler 事件、三组真实数据连续/独立进程续训/短程验证 Loss、Checkpoint 参数/optimizer/RNG 比较、推理加载、稳态吞吐和费用估算、候选配置生成。EXP003 先进行主要性能搜索，其余两组独立验证较优组合，维持原 global batch 与 tokens。默认关闭 BF16 residual、BF16 通信；不引入 FSDP/TP/PP。显存上限默认 90%，所有真实 Pilot 都需满足。耗时不可预先保证；候选测试和多次真实数据 hash 会消耗租赁时间。

注意：FP32 对照是微型 DDP 语义检查，不是三组正式规模全 FP32 对照；可选优化的真实规模对照仅比较短程 Loss，不声称跨后端逐参数等价。相同配置的独立进程 resume 要比较 checkpoint 与指标；容差沿用已有 workflow03。强制 Flash/native GQA/fused 或 compile 可选测试未通过或跳过时不参与性能筛选；如果最快候选的真实 Pilot 失败，不会自动标记其它候选为通过，需检查日志后调整配置重跑。报告成本只按真实训练稳态吞吐估算，不含编译、数据 hash、评估、保存、重启、存储和网络。真实 Pilot 使用 2 个验证 batch（不代表正式模型质量），正式评估频率仍使用原配置。CPU 比较大型 checkpoint 需要足够内存和磁盘；建议至少 64 GiB 主机内存、约 120 GiB 可用输出磁盘（取决于保存策略与共享盘）。

## 4. 验收成功后人工冻结并进入 B08

唯一成功状态为 `PASS_PENDING_MANUAL_FREEZE`，不是正式训练许可。检查 `readiness_report.json`、`*_selected_profile.json`、`*_formal_candidate.yaml`、原始日志及实际 GPU 互联、依赖、预算/参考模型精确版本、语料许可、评估协议和质量门槛；确认候选 YAML SHA256、源码快照和硬件未改变。用户确认后才调用原入口，建议 EXP001→EXP002→EXP003。以 EXP001 为例（替换实际路径、DP 数量、run-id）：

```bash
export NVIDIA_TF32_OVERRIDE=0
uv run --no-sync torchrun --standalone --nproc-per-node=4 \
  -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment \
  --config /mnt/llm_data/readiness/run001/EXP001_formal_candidate.yaml \
  --mode formal --run-id exp001_formal_001 --device cuda --confirm-formal
```

正式运行目录必须不存在；暂停/续训按原 runner 规则使用同配置、同 DP、最新 checkpoint 和同 run-id。不要手动修改已验收的正式候选配置后直接开训。B08 的 `--confirm-formal` 是原人工确认开关，不是 Workflow11 自动签发的许可证。

## 本次交付验证范围

当前执行环境 Python 3.13.5 / PyTorch 2.10.0+cpu，非原锁定 GPU 环境；缺 tiktoken、pyarrow。新增专项与可运行回归子集实际测试见 `Verification_Evidence/B07_B_All_in_One_Implementation/B07_B_implementation_validation.txt`。全量 pytest 收集因 tiktoken 缺失失败，不能声明全量通过。无 CUDA、无真实 57.89 GiB 数据，不声明迁移/目标 GPU/真实 Pilot/正式配置冻结完成。

## Cleanup & Final Hardening（最新）

EXP003 快速候选最多复测两组，Pilot 改为 8 步、4 步暂停，每次进程启动后排除 2 个性能预热步（与 LR warmup 无关）。代码交付不等于验收通过；本地全量 pytest、独立备份、GPU 验收及人工冻结仍须实际执行。历史测试记录不是本次回归结果。

本地已手工合入 Cleanup 加强版 Workflow02/11、验收 YAML 与专项 Test；未执行执行包一键清理/归档。入库记录 `51400d2` / `82ab9f8` / `000358` 仍有效。

## 002240 Cleanup 发布说明

本轮只处理归档、重复副本、同步规则和文档，不再次替换 Workflow02/11、YAML 或 Test。冻结 Evidence 原始 README 中 gitignored 字样为历史记录；当前 `.gitignore` 已为必需 ZIP 设置例外。实际验收以新报告为准。
