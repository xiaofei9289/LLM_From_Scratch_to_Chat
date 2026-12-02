# Mid-training、SFT 与 Chat

SFT 接收新版 Base Checkpoint、它对应的 Tokenizer，以及相互独立的训练与验证 JSONL。每行包含 `messages`（可选 system，随后是交替的 user 和 assistant）。模型使用共享模板，只在 assistant 正文和结束标记处计算监督损失。

```sh
uv run python -m Step06_post_training.post03_sft_data \
  --train ./data/sft/train.jsonl --val ./data/sft/val.jsonl \
  --tokenizer ./tokenizer.json --context-length 512 --output ./outputs/sft_data_revised
```

将 `Experiment_Settings/sft_configures/exp001_sft_pilot.yaml` 复制到本次实验目录，在配置中指定对应 Tokenizer、训练输出路径和实际训练步数。单设备使用：

```sh
uv run python -m Step06_post_training.post06_sft_train \
  --stage sft --parent-stage base --scope pilot \
  --parent-checkpoint ./base.pt --parent-sha256 "$BASE_SHA256" --parent-steps "$BASE_STEPS" \
  --dataset ./outputs/sft_data_revised --dataset-sha256 "$SFT_DATASET_SHA256" \
  --config ./sft_pilot.yaml
```

`BASE_SHA256` 取父 Checkpoint 的文件哈希，`BASE_STEPS` 取它已完成的训练步数，`SFT_DATASET_SHA256` 取数据目录中 `manifest.json` 的文件哈希。父阶段的 scope 应与本次训练一致。新 Checkpoint 使用 `gpt_checkpoint_v2`，后训练数据使用 `masked_dataset_v1`，旧训练产物需要重建。

Mid-training 数据通过同一个准备命令加 `--stage mid_training` 生成。可运行 `python -m Step06_post_training.post09_mid_packing --help` 查看可选的离线 packing。训练时使用 `--stage mid_training --parent-stage base`。随后用 `--stage sft --parent-stage mid_training` 启动 SFT，并提供 `--parent-dataset-sha256` 和 `--parent-base-sha256` 绑定 Mid 的训练数据和 Base 谱系。

在 Linux CUDA 上用 `torchrun --standalone --nproc-per-node=2` 替换上例的 `python` 可运行双卡。需要暂停后恢复时，首次训练加 `--stop-after-step`，随后用相同配置和 `--resume` 指定最新 SFT Checkpoint。正式 EXP001 SFT 运行 `workflow02_prepare_formal_sft prepare` 生成待审阅的数据报告和运行计划。

正式 SFT 的 `check --run-dir … --reviewed` 通过后，在目标主机的项目目录执行 `readiness.json` 中的 `commands.start`。命令会使用验收时的 Python 解释器、可见 GPU 和 Triton 设置，按冻结计划在首个核查步数暂停。确认训练结果后，使用 `commands.resume`。后续中断时保留同一份计划和凭据，用 `--resume` 指定该次训练的最新 Checkpoint。

```sh
uv run python -m Step07_chat.chat02_cli \
  --checkpoint ./sft.pt --tokenizer ./tokenizer.json --max-new-tokens 64
```

SFT 文件要求父权重、Tokenizer、数据及模板身份一致。Chat 只读取匹配这一模板的 SFT 权重。
