# 运行指南

以下命令从仓库根目录执行。先用 `uv sync --locked` 安装依赖。涉及已有权重或正式数据时，使用该实验对应的 tokenizer、checkpoint、数据版本与配置。

## 本地验证和推理

```bash
uv run --locked python -m pytest Test/test_phase_A/ -q
uv run --locked python -m Workflows.Phase_A_Base_Pipeline.end_to_end.workflow01_verify_end_to_end \
  --device cpu --version 1
```

端到端工作流按版本写入 `outputs/verification/end_to_end/v001/`。再次运行时选择未使用的版本号。已有 Base 权重时，推理入口是 `Step05_inference_pipeline.inference05_run`，参数和示例配置见 [推理设计笔记](Phase_A_Base_Pipeline/Step05_inference_pipeline.md)。

## 预训练

1. 在 [实验模板](../Experiment_Settings/pretraining_configures/) 中选择目标实验，准备匹配的冻结数据与 tokenizer。
2. 训练前验收用 `Workflow11`。在目标 Linux GPU 上用单个 Python 进程启动。下面以双卡 EXP002 为例，填入实际路径和整机每小时租金，给本次验收选一个新输出目录。

   ```bash
   uv run --locked python -m Workflows.Phase_B_Base_Model_Scaling.workflow11_final_training_readiness run \
     --experiment EXP002 --data-root "$DATA_ROOT" --gpu-only \
     --world-size 2 --hourly-price "$NODE_HOURLY_PRICE" --currency CNY \
     --output-dir "$READINESS_DIR" --formal-output-root "$FORMAL_OUTPUT_ROOT"
   ```

   `--gpu-only` 用于取得目标 GPU 证据。已取得独立备份凭证时，改用 `--backup-receipt` 和 `--confirm-independent-backup`。`PASS_PENDING_MANUAL_FREEZE` 表示该实验可进入人工配置冻结。
3. 正式训练用 `Workflow04`。核对候选 YAML 的 SHA-256、冻结资产、目标环境和实验授权后，再在正式命令中使用 `--confirm-formal`。先用 `--dry-run` 查看计划，卡数要与配置的 `budget.world_size` 一致。下面用仓库中的四卡模板演示。

   ```bash
   uv run --locked python -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment \
     --config Experiment_Settings/pretraining_configures/exp002_nanochat_185m.yaml \
     --mode formal --run-id plan --world-size 4 --dry-run
   ```

   实际运行使用 `torchrun`。将 `FROZEN_CONFIG`、`RUN_ID` 和冻结配置对应的卡数 `GPU_COUNT` 填入命令。

   ```bash
   uv run --locked torchrun --standalone --nproc-per-node="$GPU_COUNT" \
     -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment \
     --config "$FROZEN_CONFIG" --mode formal --run-id "$RUN_ID" --confirm-formal
   ```

[B07 训练前验收笔记](Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)记录数据迁移和验收细节。[B08 正式预训练笔记](Phase_B_Base_Model_Scaling/B08_formal_pretraining.md)记录正式运行与恢复细节。

## 后训练、聊天与部署

| 任务 | 入口 |
| --- | --- |
| SFT 数据准备和既有流程 | [SFT 总览](Phase_C_SFT/C00_overview.md) |
| Base → Mid → SFT 或 Base → SFT | [共享后训练入口与候选验收要求](Phase_C_Post_Training/C01_stage_pipeline_integration.md) |
| 交互式聊天 | `uv run --locked python -m Step07_chat.chat02_cli --help` |
| 评估已有 Base / Chat 权重 | [Evaluation README](../Evaluation/README.md) |
| 启动 HTTP / SSE 服务 | [Serving README](../Serving/README.md) |

## 验收产物和备份

- 日常运行 Chat、SFT 和 Serving 验证时，把各自的 `--output-root` 指向 `outputs/verification/<任务>/<运行ID>/`。三个入口分别是 [Chat 验证](../Workflows/Phase_D_Chat_Pipeline/workflow01_verify_chat.py)、[SFT 验证](../Workflows/Phase_C_SFT/workflow01_verify_before_c08.py) 和 [Serving 验证](../Workflows/Phase_F_Deployment/workflow01_verify_serving.py)。
- 正式验收结束后，把摘要、实验配置、Git 提交号、产物清单和复现所需的文件保存到 [Verification_Evidence](../Verification_Evidence/)。完整日志及大型产物随对应实验备份，摘要记录备份位置和校验值。
- [Workflow11](../Workflows/Phase_B_Base_Model_Scaling/workflow11_final_training_readiness.py) 读取冻结的 B07-A 验收 ZIP。[快照工具](../Tools/snapshot.py) 还会校验 B07-A 历史目录和 `tokenizers_and_reports.zip`。这些文件按原路径保留。
- 项目外源码快照用 `python3 Tools/snapshot.py --output-dir ../LLM_From_Scratch_to_Chat_backups/source` 生成。快照以干净的 Git 提交为准，并写出独立的 SHA-256 文件。
