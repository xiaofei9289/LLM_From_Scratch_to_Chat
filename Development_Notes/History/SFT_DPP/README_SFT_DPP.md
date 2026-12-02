# D++ SFT / Chat — 201721 替换与新增文件包

## 1. 交付与边界

基于用户提供的 `LLM_From_Scratch_to_Chat_20261127_201721(1).zip`，仅用于维护分支。原 B0614 冻结云端正式训练 release 不动。EXP001 已完成预训练为用户报告；请先完成 B08 产物与独立备份、B09 质量评估并确认是否正式 SFT。此包提供代码候选和本地功能测试，不提供实际 Base/SFT 权重、正式 SFT 数据或训练授权。不要将示例路径或训练预算直接用于生产训练。

- 替换包：包含所有变更的完整文件（不是 diff），路径相对于项目根目录；无需删除任何原始文件。
- 完整合并包：原 201721 的所有文件 + 本次变更，不包含新的模型权重；原证据归档保持不变。`SNAPSHOT_IDENTITY.txt` 保留为原 201721 Git 快照的历史身份，不是本候选的新 commit/clean 声明。
- 建议先备份/创建 Git 分支，再把替换包解压到项目根目录；或者解压完整合并包到独立目录。不要同时执行两个方案。检查 `DPP_FILE_MANIFEST.json`（基准 SHA、每个新增/替换文件前后 SHA）以确认没有覆盖其他未提交修改。

## 2. 变更内容

独立 Step06 SFT（8 个 Python 文件含 init）、独立 Step07 Chat（4 个含 init）、专项测试、pilot YAML、C/D 设计与开发记录。仅修改已有 4 个 Python 公共文件：

| 文件 | 修改 |
|---|---|
| Step04_training_pipeline/pipeline02_loss.py | 新增 reduction，默认 mean 不变 |
| Step04_training_pipeline/pipeline03_optimizer.py | 新增 adamw_only，默认 Muon+AdamW 不变 |
| Step04_training_pipeline/pipeline05_checkpoint.py | 新增 task_identity、阶段隔离、read_parent_checkpoint；旧格式兼容 |
| Step05_inference_pipeline/inference01_loader.py | 可选 require_sft_template，默认 Base loader 不变 |
| pyproject.toml | Step06/07 包发现、SFT YAML package-data，无新依赖 |

原 Pretrain Trainer、Pretrain Entry、Step00–03、Step05 generator、冻结实验 YAML 均不修改。Checkpoint 公共工具保留原物理位置，避免迁移旧 import。无文件删除。完整清单见 manifest。

## 3. 目标环境验证（Mac/Linux 项目根目录）

```bash
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv run --no-sync python -m pytest Test/test_phase_C -v
uv run --no-sync python -m pytest Test -q
```

本次容器无 tiktoken/pyarrow，真实 tiktoken 测试跳过；目标环境必须运行并通过。锁文件无新依赖，本次未实测 uv lock。CPU 结果为 `72 passed, 2 skipped`，原 Step03/04 63 项通过，SFT 9 项通过（含 Gloo 两进程梯度及 resume）。见 `Verification_Evidence/C00_DPP_CPU/cpu_tests.log`。不能作为正式 GPU 验收。

## 4. 准备用户实际 SFT 数据（B09 通过之后）

先将真正 Base 权重与对应 tokenizer.json 放在只读独立目录；根据 Base Checkpoint 的 context length 准备 train/val JSONL，不重新训练 tokenizer。输入示例（train 和 val 必须不同）：

```json
{"messages":[{"role":"system","content":"请简明回答。"},{"role":"user","content":"1+1等于几？"},{"role":"assistant","content":"2。"}]}
```

准备命令（以下路径仅示例；替换实际路径。EXP001 context 512）：

```bash
uv run --no-sync python -m Step06_post_training.post03_sft_data --train data/sft/train.jsonl --val data/sft/val.jsonl --tokenizer outputs/EXP001/tokenizer.json --context-length 512 --output datasets/sft_exp001_v001
```

检查 `manifest.json` 的过滤率、padding_ratio、supervised_ratio、去重及 SHA；不允许覆盖已有 dataset。正式数据来源、许可、分割和质量需独立审计。

## 5. SFT 运行与恢复

复制并编辑 `Experiment_Settings/sft_configures/exp001_sft_pilot.yaml`；明确 tokenizer_path 与独立 checkpoint_dir。示例为 CPU FP32 20 steps，不是正式预算；真实 104M CPU 可能较慢。仅功能 pilot 可使用替代小模型，真实正式训练必须经 B09。以下 `base_final.pt` 必须替换成真实 B08 最终权重路径。

```bash
uv run --no-sync python -m Step06_post_training.post06_sft_train --base-checkpoint outputs/EXP001/base_final.pt --dataset datasets/sft_exp001_v001 --config Experiment_Settings/sft_configures/exp001_sft_pilot.yaml --stop-after-step 5
uv run --no-sync python -m Step06_post_training.post06_sft_train --base-checkpoint outputs/EXP001/base_final.pt --dataset datasets/sft_exp001_v001 --config Experiment_Settings/sft_configures/exp001_sft_pilot.yaml --resume outputs/EXP001_sft_pilot/checkpoints/checkpoint_step_5.pt
```

保持同一 max_steps、配置、data、parent、topology、worker；resume 仅允许原目录最新 checkpoint。不要重用预训练输出目录。普通训练不加 --stop-after-step。云端双卡测试：另存新配置，修改 device: cuda、precision: bf16（或 fp32），独立输出目录；保持 gradient_communication: fp32；在正式 SFT 前先做目标环境短程重复与 resume。

```bash
uv run --no-sync torchrun --standalone --nproc_per_node=2 -m Step06_post_training.post06_sft_train --base-checkpoint outputs/EXP001/base_final.pt --dataset datasets/sft_exp001_v001 --config /path/to/sft_gpu_pilot.yaml
```

## 6. 定量评估、独立 Chat Generation

```bash
uv run --no-sync python -m Step06_post_training.post07_sft_evaluate --checkpoint outputs/EXP001_sft_pilot/checkpoints/checkpoint_step_20.pt --tokenizer outputs/EXP001/tokenizer.json --dataset datasets/sft_exp001_v001 --output outputs/EXP001_sft_pilot/eval.json --device cpu
uv run --no-sync python -m Step07_chat.chat02_cli --checkpoint outputs/EXP001_sft_pilot/checkpoints/checkpoint_step_20.pt --tokenizer outputs/EXP001/tokenizer.json --max-new-tokens 64 --device cpu
```

CLI `/reset` 清空历史，`/quit` 退出；超出上下文预算报错，不自动截断。固定 prompts JSONL 每行例如 `{"messages":[{"role":"user","content":"解释什么是梯度下降。"}]}`，以 user 结束，可含历史轮次。

```bash
uv run --no-sync python -m Step07_chat.chat03_evaluate --checkpoint outputs/EXP001_sft_pilot/checkpoints/checkpoint_step_20.pt --tokenizer outputs/EXP001/tokenizer.json --prompts data/sft/eval_prompts.jsonl --output outputs/EXP001_sft_pilot/chat_generation.json --device cpu
```

定量 NLL/PPL 是 Assistant-only，不能直接与全量 Base PPL 对照；生成报告需人工判定，不声称自动评价质量。正式 SFT 数据、预算、真实词表端到端、GPU/NCCL、BF16/compile、显存及实际多轮输出仍待验收。

## 7. 笔记与后续步骤

- `Development_Notes/Phase_C_SFT/C00_overview.md`：D++ 架构与因果关系。
- `Development_Notes/Phase_C_SFT/C01_C07_sft_implementation.md`：对话模板、数据、数学推导、训练、继承与验收。
- `Development_Notes/Phase_D_Chat_Pipeline/D00_chat_engine.md`：独立聊天层。
- Project_Roadmap / Development_Log / Pending_Verification 与 B00/B08：追加用户报告的预训练完成状态，保留历史证据。

先合并与本地测试，再 B08 产物/B09 完成、真实 SFT 数据审核、CPU/单卡 pilot、双卡 GPU 验收、正式配置冻结和授权。暂不进入 DPO/GRPO、Packing、服务化部署。
