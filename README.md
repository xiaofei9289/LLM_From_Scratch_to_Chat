# LLM From Scratch to Chat

用 Python 和 PyTorch 从零实现 GPT，覆盖语料处理、预训练、推理、后训练和聊天，并提供模型评估与服务部署入口。

## 从哪里读代码

| 阶段 | 实现 |
| --- | --- |
| 00 · 语料 | [数据源、读取和划分](Step00_corpus/) |
| 01 · 分词 | [BPE Tokenizer](Step01_tokenizer/) |
| 02 · 数据 | [编码、Dataset 和 DataLoader](Step02_data/) |
| 03 · 模型 | [GPT 和 Transformer 组件](Step03_model/) |
| 04 · 预训练 | [训练、DDP 和 checkpoint](Step04_training_pipeline/) |
| 05 · 推理 | [加载、采样、KV Cache 和生成](Step05_inference_pipeline/) |
| 06 · 后训练 | [SFT 和共享后训练流水线](Step06_post_training/) |
| 07 · 聊天 | [Chat Engine 和命令行](Step07_chat/) |

[Workflows](Workflows/) 提供运行和验证入口，[Experiment_Settings](Experiment_Settings/) 存放实验配置，[Test](Test/) 存放回归测试。[Evaluation](Evaluation/README.md) 和 [Serving](Serving/README.md) 分别说明模型评估和服务部署。

## 快速开始

使用 Python 3.12 和 uv。在项目根目录安装锁定的依赖并运行 Phase A–D 回归。训练和推理依赖由 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock) 定义。

```bash
uv sync --locked
uv run --locked python -m pytest Test/test_phase_A Test/test_phase_B Test/test_phase_C Test/test_phase_D -q
```

只验证 Phase A 时，将测试路径换成 `Test/test_phase_A/`。Phase E 和 F 的测试依赖及命令见 [Evaluation](Evaluation/README.md) 和 [Serving](Serving/README.md)。

用已有 SFT 权重体验聊天时，把下面两个路径替换成同一次训练所用的 checkpoint 和 tokenizer。

```bash
uv run --locked python -m Step07_chat.chat02_cli \
  --checkpoint /path/to/sft-checkpoint.pt \
  --tokenizer /path/to/tokenizer.json \
  --device cpu
```

## 运行和验收

- [运行指南](Development_Notes/Runbook.md) 收录 CPU 端到端验证、预训练、推理、聊天和部署命令。
- [后训练总览](Development_Notes/Phase_C_Post_Training/C00_overview.md) 说明 Base → Mid → SFT 和 Base → SFT 两条路径。共享后训练入口处于候选验收阶段。
- [路线图](Development_Notes/Project_Roadmap.md) 和 [待验收清单](Development_Notes/Pending_Verification.md) 分别记录里程碑和后续检查。2026-12-01 的 Stage00–07 云端技术验收使用提交 `e134f42`，具体覆盖范围见 [最终报告](Verification_Evidence/Stage07_Cloud_Acceptance_20261201/Final_Acceptance_Report.md)。
- [开发日志](Development_Notes/Development_Log.md) 提供历史决策和归档入口。

本地语料放在 `datasets/`，日常运行产物放在 `outputs/`。正式验收记录随 [Verification_Evidence](Verification_Evidence/) 管理。
