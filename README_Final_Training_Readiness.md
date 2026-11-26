# B07-B All-in-One Final Training Readiness

基准：`LLM_From_Scratch_to_Chat_20261126_232455(1).zip`，SHA256 `4e32bad7b66077dcf00e4c5ce2cc1d2c7a72505202149ec409350cdd1a52c949`。本交付仅更新编排/验证，不改变 Step00–05、模型、正式数据、原始证据或 uv.lock。使用新的输出目录，保留旧证据。B08 尚未授权。

## 1. 一次性更新并本地测试

将补丁内文件按原相对路径覆盖到 232455 根目录（或解压完整候选 ZIP 到新目录）。无需重复旧补丁，不要覆盖已有 datasets/outputs。Windows / Linux 都可先运行：

```bash
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv run --no-sync python -m pytest Test -q
```

本机专项测试通过不意味着 GPU 验收通过。CUDA optional tests 未通过时不可启用相关优化。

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

当前执行环境 Python 3.13.5 / PyTorch 2.10.0+cpu，非原锁定 GPU 环境；缺 tiktoken、pyarrow。新增专项与可运行回归子集实际测试见 `B07_B_implementation_validation.txt`。全量 pytest 收集因 tiktoken 缺失失败，不能声明全量通过。无 CUDA、无真实 57.89 GiB 数据，不声明迁移/目标 GPU/真实 Pilot/正式配置冻结完成。
