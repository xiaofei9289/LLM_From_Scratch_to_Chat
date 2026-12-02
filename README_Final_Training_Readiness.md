# 正式预训练准备与验收

每次选择一个实验。保留实验 YAML 的模型尺寸、语料配额、全局 batch 和 token 预算，并用新格式准备 Tokenizer、Dataset 和 Checkpoint。

## 准备并冻结新数据

```sh
export LLM_CORPUS_ROOT=/path/to/llm-data
uv run --extra hf python -m Workflows.Phase_B_Base_Model_Scaling.workflow08_prepare_formal_corpus \
  --run-id revised_exp001 --only-minimind --audit-workers 4 --encoding-workers 4

uv run python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness freeze-data \
  --data-root "$LLM_CORPUS_ROOT" \
  --prepared-run "$LLM_CORPUS_ROOT/formal_preparation/revised_exp001" \
  --output ./revised_inventory.json
```

正式语料准备保留任务内并行和实验级已完成产物复用。每个新数据版本会保存文件清单、划分审计、Tokenizer 身份和三个索引。Hub 下载使用固定 revision；如需指定镜像，可显式设置 `HF_ENDPOINT`。保留 `revised_inventory.json` 作为后续迁移与验证的输入。

## 备份与目标 GPU 验收

`workflow11_final_training_readiness list-files --inventory … --output …` 可生成复制清单。用 `verify-data --inventory … --data-root … --receipt …` 在备份根目录校验文件。目标 Linux 主机运行：

```sh
uv run python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness run \
  --experiment EXP001 --inventory ./revised_inventory.json \
  --data-root /path/to/restored-data --backup-receipt ./backup_receipt.json \
  --confirm-independent-backup --world-size 2 \
  --output-dir ./outputs/readiness_revised --formal-output-root ./outputs/experiments \
  --hourly-price 0 --currency CNY
```

`--hourly-price` 用节点实际小时价格填写。验收包括实际文件校验、DDP 与续训对照、短程训练、显存和吞吐测量，以及加载本次 Checkpoint 生成。若只执行 GPU 验收，可用 `--gpu-only`，报告会保留备份待验证状态。

核对验收报告后，用同一次验收输出的报告和候选配置启动正式训练。以下示例使用上述双卡验收的产物。

```sh
uv run torchrun --standalone --nproc-per-node=2 \
  -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment \
  --config ./outputs/readiness_revised/EXP001_formal_candidate.yaml \
  --readiness-report ./outputs/readiness_revised/readiness_report.json \
  --mode formal --confirm-formal --run-id exp001_revised
```

正式入口要求目标 GPU 验收和独立备份均通过。报告绑定候选配置、语料、词表、源码、`uv.lock`、运行环境和 Rank 数。续训使用相同的配置、验收报告和 run ID，再加 `--resume` 指定该次训练的最新 Checkpoint。
