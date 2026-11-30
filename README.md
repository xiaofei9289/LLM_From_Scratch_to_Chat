> **最新执行入口：** [单实验训练验收说明](README_Final_Training_Readiness.md)。旧三组集中运行及 Windows 验收流程仅为历史。

> **2026-11-30 Stage04 候选设计更新：** 现行维护路径改为 DDP Only，移除 DeviceMesh 与三维并行规划。旧拓扑字段仅保留在历史配置/Checkpoint 兼容协议，TP/PP/FSDP/ZeRO 不可执行。验证入口改为 `python -m Workflows.Phase_B_Base_Model_Scaling.workflow00_verify_ddp_runtime --device cpu`（多进程使用 torchrun）。引入共享 BaseTrainer，保留 Pretraining/SFT 独立 train_step。以下历史设计与验收结论不覆盖、不重跑；新候选仍待 MacBook/GPU 验收。


# LLM From Scratch to Chat

从零构建一个模块化 GPT 语言模型，逐步完成 Tokenizer、Data Pipeline、Model Architecture、Pretraining、阶段性验证与 Inference，并为后续 Post-Training 和 Chat Model 开发奠定基础。

本项目参考 Stanford CS336 与 Nanochat 的设计思路，结合自己的 Python / PyTorch 实现。目标是理解各个模块的原理及其相互依赖关系，而不是直接复刻完整的工业级训练框架。

当前维护基准：MacBook 的 `20261127_002240` 源码及其后续 Cleanup 发布版本。MacBook 是唯一源码维护端；Windows 台式机与 Linux 云端仅同步、验证和训练。Phase A 已冻结，B07-A 三组正式数据已验收，B07-B All-in-One 已实现，尚待本地锁定环境回归、独立数据备份/迁移、目标 GPU 验收及人工配置冻结；B08 仍 No-Go。实际发布身份以 Git commit 或冻结源码 ZIP SHA256 为准。

## 1. 项目进度

| Step | 模块 | 当前状态 |
| --- | --- | --- |
| Step00 | Corpus | 原始语料解析、读取与划分 |
| Step01 | Tokenizer | 已实现 |
| Step02 | Data Pipeline | 已实现 |
| Step03 | GPT Model Architecture | 已实现 |
| Step04 | Training Pipeline | 已实现 |
| Step05 | Inference Pipeline | 已实现模型加载、采样、KV Cache、Streaming、同 Prompt Batch Generation；专项验证与性能测试已完成 |
| Phase B | Base Model Scaling | B00–B06 必要实现完成；B07-A 正式数据已验收；B07-B All-in-One 待实际验收；B06.5–9 暂缓 |
| 后续 | Post-Training / SFT / Chat Model | 尚未实现 |

Phase A 历史验收：阶段性检查 595/595（含重复检查）、整体回归 140/140、CPU/CUDA E2E 各 12/12，产物一致性检查通过。目录重组后本地复验已通过：Readiness 61/61、Regression 140/140、Strict Resume 18/18、CUDA v003 和 CPU v004 E2E 各 12/12（累计 243 项检查，非独立用例）。工程通过验收不等于模型生成质量达标。详见 [最终验收记录](Development_Notes/Phase_A_Base_Pipeline/Project_Final_Verification.md)。

## 2. 整体架构

```mermaid
flowchart TD
    A[Raw Corpus] --> P[Corpus: Sources / Reader / Split]
    P --> B[Step01: BPE Tokenizer Training]
    B --> C[Tokenizer JSON]
    P --> D[Step02: Data Preparation]
    C --> D
    D --> E[Token Bin + Memmap + Indices]
    E --> F[Dataset / DataLoader]
    C --> G[Step03: Model Config + GPT]
    F --> H[Step04: Pretraining]
    G --> H
    H --> I[Base Model Checkpoint]
    I --> J[Step05: Inference Engine]
    C --> J
    J --> K[Prefill / Sampling / Decode]
    K --> L[Text / Streaming / Batch Generation]
    H -.-> M[Tests / Workflows]
    I -.-> M
    J -.-> M
    I -.-> N[Future: Post-Training]
```

训练阶段通过 Next-Token Prediction 更新模型权重；推理阶段加载已有权重，通过自回归生成得到新 Token，不再进行参数更新。Tokenizer 贯穿数据准备、训练和推理，必须保持身份一致。

## 3. 项目目录

```text
LLM_From_Scratch_to_Chat/
├── Step00_corpus/
│   ├── corpus00_config.py
│   ├── corpus01_sources.py
│   ├── corpus02_reader.py
│   └── corpus03_split_train_val.py
├── Step01_tokenizer/
│   ├── tokenizer00_config.py
│   ├── tokenizer01_bpe_core.py
│   ├── tokenizer02_tokenizer.py
│   ├── tokenizer03_train_bpe.py
│   └── tokenizer04_train_tokenizer.py
├── Step02_data/
│   ├── data00_config.py
│   ├── data01_preparation.py
│   ├── data02_binary_writer.py
│   ├── data03_indexed_corpus.py
│   ├── data04_index_builder.py
│   ├── data05_get_dataset.py
│   ├── data06_data_loader.py
│   └── data07_prepare_dataset.py
├── Step03_model/
│   ├── model00_configure/
│   │   └── model00_config.py
│   ├── model01_components/
│   │   ├── component01_embedding.py
│   │   ├── component02_norm.py
│   │   ├── component03_rope.py
│   │   ├── component04_attention.py
│   │   ├── component05_mlp.py
│   │   └── component06_kv_cache.py
│   ├── model02_transformer_blocks/
│   │   └── transformer_block.py
│   └── model03_GPT_model/
│       └── gpt_model.py
├── Step04_training_pipeline/
│   ├── pipeline01_configure.py
│   ├── pipeline02_loss.py
│   ├── pipeline03_optimizer.py
│   ├── pipeline04_scheduler.py
│   ├── pipeline05_checkpoint.py
│   ├── pipeline06_evaluator.py
│   ├── pipeline07_base_trainer.py
│   ├── pipeline07_trainer.py
│   ├── pipeline08_pretrain.py
│   └── pipeline09_parallelism/
├── Step05_inference_pipeline/
│   ├── inference00_config.py
│   ├── inference01_loader.py
│   ├── inference02_sampling.py
│   ├── inference03_generator.py
│   ├── inference04_engine.py
│   └── inference05_run.py
├── datasets/                 # 运行后生成或自行准备
├── outputs/                  # 运行后生成
├── Experiment_Settings/
│   ├── config_loader/
│   │   └── config_loader.py
│   └── pretraining_configures/
│       ├── exp001_minimind_104m.yaml
│       ├── exp002_nanochat_185m.yaml
│       └── exp003_nanochat_d20_561m.yaml
├── Test/
│   ├── test_phase_A/          # 原有 8 个测试文件
│   └── test_phase_B/
│       ├── test_phaseb01_model_configs.py
│       ├── test_phaseb02_parallel_foundation.py
│       ├── test_phaseb03_ddp.py
│       ├── test_phaseb04_mixed_precision.py
│       └── test_phaseb05_distributed_checkpoint.py
├── Workflows/
│   ├── Phase_A_Base_Pipeline/
│   │   ├── environment_validation/
│   │   ├── step00_corpus/
│   │   ├── step01_tokenizer/
│   │   ├── step02_data/
│   │   ├── step03_model/
│   │   ├── step04_training/
│   │   ├── step05_inference/
│   │   └── end_to_end/
│   ├── Phase_B_Base_Model_Scaling/
│   ├── Phase_C_SFT/
│   ├── Phase_D_Chat_Pipeline/
│   ├── Phase_E_Model_Evaluation/
│   └── Phase_F_Deployment/
├── Development_Notes/
│   ├── Project_Roadmap.md
│   ├── Phase_A_Base_Pipeline/  # 7 份验收文档
│   ├── Phase_B_Base_Model_Scaling/  # B00–B06
│   ├── References/
│   ├── Phase_C_SFT/
│   ├── Phase_D_Chat_Pipeline/
│   ├── Phase_E_Model_Evaluation/
│   └── Phase_F_Deployment/
├── Archive/  # 已完成 B07-A 历史脚本与文档
├── Verification_Evidence/  # 冻结验收证据
├── README_Final_Training_Readiness.md
├── pyproject.toml
├── uv.lock
├── .python-version
└── README.md
```

省略 `__init__.py` 等辅助文件。所有实际 Python 代码包（包括 Test）使用空 `__init__.py`，setuptools 使用普通包发现（`namespaces = false`）；Test 不进入安装包。实验 YAML 所在目录也作为普通资源包安装。纯文档目录和预留空目录不添加 `__init__.py`。

### 3.1 Workflow 组织规则

Phase A 按核心 Step 组织模块级验证；环境验证独立于 Step00 Corpus，端到端验证独立于各 Step。每个子目录内独立编号 `workflow01_*.py` 等。Phase B 当前按系统级任务扁平编号 `workflow00_*.py` 至 `workflow11_*.py`；Workflow11 是当前集中验收入口。

| Phase A Workflow 子目录 | 对应核心模块 |
| --- | --- |
| `environment_validation` | 全项目运行环境（Step00–05） |
| `step00_corpus` | `Step00_corpus` |
| `step01_tokenizer` | `Step01_tokenizer` |
| `step02_data` | `Step02_data` |
| `step03_model` | `Step03_model` |
| `step04_training` | `Step04_training_pipeline` |
| `step05_inference` | `Step05_inference_pipeline` |
| `end_to_end` | 全流水线集成验证 |

Corpus 不依赖任何 Step；Step01 仅接收文本与输出路径；Step02 使用 Corpus 和 Step01 的词表。

## 4. 运行环境

- Python >= 3.12（项目 `.python-version` 为 3.12）
- uv：依赖与虚拟环境管理
- PyTorch、NumPy、tiktoken、regex、PyArrow、requests、PyYAML：具体版本见 `pyproject.toml` 与 `uv.lock`
- 当前项目配置要求 `torch>=2.15.0`，Windows / Linux 的 torch 来源为 CUDA 13.2 专用索引；macOS 使用默认 PyPI 来源。安装前确认所需版本和平台 wheel 可用。
- 当前训练及推理的 `device="auto"` 默认选择 CUDA（可用时）或 CPU，不自动选择 MPS。显式使用 MPS 时需另行验证算子与精度支持。

在项目根目录执行 `uv sync`。测试使用 pytest，可通过 `uv run --with pytest` 临时安装，无需改变项目的运行时依赖或锁文件。

## 5. 快速开始：阶段验证与真实语料小规模试跑

### 5.1 独立验证 Corpus / Step01

```bash
uv run --with pytest python -m pytest Test/test_phase_A/test_step00_corpus.py Test/test_phase_A/test_step01_tokenizer.py -q
```

测试使用临时目录与人工语料，不读取真实数据、不覆盖正式 Tokenizer。其中 Step01 隔离测试在只复制 Step01 源码的独立 Python 进程中执行训练、保存、加载和编解码。

### 5.2 使用真实语料训练 Tokenizer

准备 `datasets/raw/` 下的 TXT、JSONL 或 Parquet 文件。若需指定其他来源，编辑两个 Workflow 中的 `SOURCE_CONFIG`，显式指定 Train/Val 文件或目录，保持来源、划分比例和 seed 一致。Stage00 Minimal 只支持本地路径或结构化 HF 来源，不自动读取旧下载清单；正式语料仍使用固定身份清单，下载策略见 [Stage00 Minimal](Development_Notes/Phase_A_Base_Pipeline/Stage00_HF_Download_Policy.md)。

```bash
uv run python -m Workflows.Phase_A_Base_Pipeline.step01_tokenizer.workflow01_train_tokenizer
```

默认小规模配置：训练字符上限 300,000、单篇 2,000 字符、词表目标 1,024，产物 `outputs/tokenizer.json`。如需保留旧词表，请先备份或修改 `OUTPUT_PATH`，并同步后续 Dataset、TrainingConfig 和 InferenceConfig 的 tokenizer_path。

### 5.3 验证 Step02 并准备 Dataset

```bash
uv run --with pytest python -m pytest Test/test_phase_A/test_step02_corpus_integration.py -q
uv run python -m Workflows.Phase_A_Base_Pipeline.step02_data.workflow01_prepare_dataset
```

默认试跑使用最多 1,000 篇训练文档、100 篇验证文档、Context Length 128，输出 `outputs/data_trial/v001`。重复准备时请修改 `DATA_CONFIG.output_dir`（如 `v002`），不可覆盖已经存在的版本。`DataConfig` 的通用默认值保持原样，新增 `tokenizer_path` 参数。

当前 Phase A 已包含训练、断点续训、生成质量评估及端到端验收 Workflow。旧版编号 Workflow 01–13 仅作为第 10 节的历史记录。

### 5.4 运行推理

在 `Step05_inference_pipeline/inference00_config.py` 中确认 `checkpoint_path`、`tokenizer_path` 和 `prompt`。

```bash
uv run python -m Step05_inference_pipeline.inference05_run
```

默认配置保留历史 2000 步实验 Checkpoint 路径，使用 Streaming 输出文本；如未生成该产物，请将 `checkpoint_path` 和 `tokenizer_path` 同时指向本地实际存在且相互匹配的模型与词表。

### 5.5 Phase A 整体回归与端到端复验

在项目根目录运行：

```bash
uv run --with pytest python -m pytest Test/test_phase_A/ -q
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step04_training.workflow02_verify_resume --device cpu
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.end_to_end.workflow01_verify_end_to_end --device cpu --version 3
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.end_to_end.workflow01_verify_end_to_end --device cuda --version 4
```

`--version 3` / `4` 仅为示例，须选择尚未使用的版本号；CUDA 命令要求 CUDA 可用。复验不覆盖已有 E2E 产物。其他专项命令见 Phase A 开发笔记。

## Step00 — Corpus

`Step00_corpus/` 负责语料配置、来源解析、下载、TXT / JSONL / Parquet 读取与确定性 Train / Val 划分。它不依赖后续阶段；Step01 Workflow 只取训练文档，Step02 复用相同语料配置。

## 6. Step01 — Tokenizer

实现 Byte-Level BPE：自行实现 BPE Training，使用 tiktoken 完成 Encoding、Decoding 和 Batch Encoding。

```text
Training Documents
  → 限制总字符量 / 单篇字符量
  → Pre-tokenization
  → UTF-8 Bytes + Pre-token Frequency
  → Pair Frequency / BPE Merge
  → Vocabulary + Merge Rules + Special Tokens
  → Tokenizer JSON
```

| 文件 | 职责 |
| --- | --- |
| `tokenizer00_config.py` | Tokenizer 训练参数 |
| `tokenizer01_bpe_core.py` | BPE 基础定义和表结构 |
| `tokenizer02_tokenizer.py` | Tokenizer 编解码、保存与加载、文件指纹 |
| `tokenizer03_train_bpe.py` | Python BPE 训练过程 |
| `tokenizer04_train_tokenizer.py` | 接收训练文档、限制语料规模、训练并保存 |

Tokenizer 训练函数只接收调用方提供的文本；真实语料 Workflow 通过 Corpus 只传入训练集文档，不使用验证集训练词表。其产物为 `outputs/tokenizer.json`。Python BPE 训练的资源消耗随语料规模增长，因此应从小规模配置开始。

## 7. Step02 — Data Pipeline

采用离线 Tokenization、连续 Token Packing、二进制存储与 NumPy Memmap。

```text
TXT / JSONL / Parquet
  → 统一读取文档
  → 使用现有 Train / Val 或按文档划分
  → Batch Encoding + BOS 文档边界
  → Token Bin + Document Offsets + Metadata
  → Memmap
  → Document / Sample / Shuffle Index
  → GPTDataset
  → DataLoader
  → X, Y
```

- Document Index 决定逻辑文档顺序；Sample Index 决定样本在逻辑 Token 流中的边界；Shuffle Index 决定样本读取顺序。
- 训练样本允许跨文档，文档使用 BOS 标记边界；当前没有独立文档 Attention Mask，也不保证每个样本从 BOS 开始。
- 每个样本读取 `context_length + 1` 个 Token，形成错开一位的 `X` 和 `Y`，二者长度均为 `context_length`。
- 词表不超过 65,536 个 Token 时使用 `uint16`，否则使用 `uint32`。
- Dataset 构建采用独立版本目录，完成后写入 `_SUCCESS`；不要直接修改已发布的 Dataset 文件。

典型输出：

```text
outputs/data_trial/v001/
├── train.bin
├── train.offsets.bin
├── train.meta.json
├── val.bin
├── val.offsets.bin
├── val.meta.json
├── indices/
│   ├── train_document_idx.npy
│   ├── train_sample_idx.npy
│   ├── train_shuffle_idx.npy
│   ├── train_index_meta.json
│   └── val_*                 # 验证数据充足时生成对应索引
└── _SUCCESS
```

`data07_prepare_dataset.py` 是数据准备入口；`data05_get_dataset.py` 根据索引读取样本，`data06_data_loader.py` 负责组装 Batch。修改 Context Length 或 Tokenizer 后，需要重新构建匹配的新 Dataset 版本。

## 8. Step03 — GPT Model Architecture

Decoder-only Transformer，支持以下组件：

| 组件 | 实现 |
| --- | --- |
| Embedding | Token Embedding |
| Position | 全模型共享 RoPE |
| Normalization | RMSNorm、Q/K Normalization |
| Attention | Causal SDPA，支持 MHA / GQA / MQA |
| MLP | SwiGLU 或 ReLU² |
| Residual | 标准残差；可选 Residual Scaling 与 Embedding Residual |
| Output | LM Head，可选 Weight Tying |
| Inference | 每层可选 Static KV Cache |

```text
Input IDs [B, T]
  → Token Embedding [B, T, D]
  → N × Transformer Block
  → Final RMSNorm
  → LM Head
  → Logits [B, T, V]
```

训练与推理复用同一个 `GPT.forward()`；只有推理时才传入 KV Cache，训练不依赖缓存。

模型配置位于 `Step03_model/model00_configure/model00_config.py`。历史实验与旧 Checkpoint 回退的小模型使用 `d_model=128`、2 层、4 个 Attention Heads、`d_ff=512`、Context Length 128；词表大小从实际 Tokenizer 读取，而不是固定写死。

## 9. Step04 — Training Pipeline

```text
DataLoader → X / Y → GPT Forward → Logits → Cross-Entropy Loss
  → Backward → Gradient Accumulation → Gradient Clipping
  → Optimizer Step → Global Step
  → 定期 Validation / Checkpoint → 继续训练
```

| 文件 | 职责 |
| --- | --- |
| `pipeline01_configure.py` | 训练配置 |
| `pipeline02_loss.py` | PyTorch Cross-Entropy |
| `pipeline03_optimizer.py` | Muon + AdamW 参数分组及优化器 |
| `pipeline04_scheduler.py` | 基于 Global Step 的无状态 Linear Warmup + Cosine Decay |
| `pipeline05_checkpoint.py` | 保存与恢复训练状态、数据身份与随机状态 |
| `pipeline06_evaluator.py` | Validation Loss、Perplexity |
| `pipeline07_trainer.py` | 训练循环、梯度累积、评估与保存 |
| `pipeline08_pretrain.py` | 运行环境、数据、模型、优化器和 Trainer 的组装入口 |

Muon 用于 Transformer Blocks 中的 Linear 权重；其余可训练参数由 AdamW 处理。训练配置支持 `fp32`（默认）及 `bf16`（原生 AMP）；正式候选使用 BF16。

每个 optimizer step 的 Token 数（当前单进程训练）：

```text
tokens_per_step = micro_batch_size × gradient_accumulation_steps × context_length
```

### Checkpoint 与一致性

新版 Checkpoint 保存模型权重、AdamW / Muon 状态、Global Step、模型配置、训练配置、Tokenizer SHA256、Dataset SHA256 和 Python / NumPy / PyTorch / CUDA 随机状态。使用临时文件完成写入后替换目标文件，加载采用 `weights_only=True`。

Resume Training 的目标是在相同数据、配置和运行条件下延续原训练任务；它不是任意修改数据或训练计划后继续训练。跨硬件或不同算子实现不保证逐位一致。旧版 Checkpoint 缺失身份字段时，兼容加载不代表能够完成严格身份验证。

### 自定义训练

以下是独立的小规模训练示例（不是新增 Workflow）。先完成第 5 节的数据准备，再将代码保存为根目录下的运行脚本。词表大小与 Context Length 必须与 Dataset 匹配。

```python
import json
from pathlib import Path

from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline08_pretrain import run_pretraining


def main():
    tokenizer_path = "outputs/tokenizer.json"
    vocab_size = len(json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))["vocab"])
    model_config = BaseModelConfig(
        vocab_size=vocab_size, context_length=128,
        d_model=128, n_layers=2, n_heads=4, d_ff=512,
    )
    train_config = TrainingConfig(
        micro_batch_size=2, gradient_accumulation_steps=1,
        max_steps=10, warmup_steps=2, log_interval=1,
        eval_interval=5, eval_batches=2, checkpoint_interval=5,
        checkpoint_dir="outputs/checkpoints_trial", tokenizer_path=tokenizer_path,
    )
    run_pretraining(model_config, train_config, "outputs/data_trial/v001")


if __name__ == "__main__":
    main()
```

恢复训练时可传入 `resume_path`，并保持兼容的训练配置与数据版本。上述示例需在项目声明的 PyTorch 环境中验证。

## 10. 阶段性验证（历史实验说明）

以下 Workflow 01–13 为旧版实验记录，并非当前入口清单；即使个别文件同名，也不代表旧版脚本仍存在。当前可运行的测试和 Workflow 见第 5 节。

| Workflow 文件 | 功能 |
| --- | --- |
| `workflow01_check_environment.py` | 环境及关键算子检查 |
| `workflow02_download_data.py` | 下载 ClimbMix 分片 |
| `workflow03_train_tokenizer.py` | 小规模真实语料 BPE 训练 |
| `workflow04_prepare_data.py` | 小规模 Dataset 准备 |
| `workflow05_verify_dataset.py` | Dataset / DataLoader 验证 |
| `workflow06_smoke_train.py` | 10 步训练试跑 |
| `workflow07_verify_resume.py` | 第 5 步恢复至第 10 步 |
| `workflow08_verify_consistency.py` | 连续训练与恢复训练对比 |
| `workflow09_verify_learning.py` | 500 步学习能力实验 |
| `workflow10_generate_text.py` | 500 步模型文本生成 |
| 旧版 Scaling 实验（历史记录，非当前入口） | 1000 / 2000 步训练对比 |
| `workflow12_compare_generation.py` | 相同采样设置下比较文本生成 |
| `workflow13_evaluate_generation.py` | 统一验证集定量评估与多设置生成对比 |

模型评估包含两部分：

- **Validation Loss / PPL**：定量衡量验证集 Next-Token Prediction 能力。PPL = exp(Validation Loss)。
- **Generation Evaluation**：观察不同 Prompt 与 Sampling 设置下的生成文本。Loss 降低不保证模型已具备指令遵循、对话能力或稳定的生成质量。

Workflow 13 输出 `validation.csv`、`generation.csv`、`generation.txt` 到 `outputs/generation_evaluation/`。三个模型各生成 5 条 Greedy 和 9 条 Sampling 样本，合计 42 条。

## 11. Step05 — Inference Pipeline

| 文件 | 职责 |
| --- | --- |
| `inference00_config.py` | 路径、生成、设备配置与旧模型配置回退 |
| `inference01_loader.py` | 恢复模型结构、加载权重和 Tokenizer、身份校验、eval 模式 |
| `inference02_sampling.py` | Greedy / Temperature / Top-K、特殊 Token 过滤、批量采样 |
| `inference03_generator.py` | Prefill / Decode、统一生成循环、Streaming、Batch Generation |
| `inference04_engine.py` | 统一用户接口，模型加载一次后复用 |
| `inference05_run.py` | 命令行 Streaming 运行入口 |

KV Cache 底层实现位于 Step03 的 `component06_kv_cache.py`；Step05 管理缓存使用策略。

### 11.1 推理流程

```mermaid
flowchart TD
    A[Checkpoint + Tokenizer] --> B[Load Model / eval]
    B --> C[Prompt Encoding + BOS]
    C --> D[Prefill: Prompt Forward]
    D --> E[Last-position Logits]
    D --> F[Per-layer KV Cache if enabled]
    E --> G[Sampling]
    G --> H[Next Token]
    H --> I{Stop?}
    I -->|Yes| J[Decode Token IDs into text]
    I -->|No| K{Cache usable?}
    F -.-> K
    K -->|Yes| L[Decode: only new Token]
    K -->|No| M[Full Forward on latest context window]
    L --> E
    M --> E
```

Prefill 计算整个有效 Prompt 的表示和最后位置 Logits，并在启用缓存时保存各层 K/V。Sampling 从 Logits 选择下一个 Token；Decode 将新 Token 输入模型并复用历史 K/V，计算下一轮 Logits。缓存不参与采样决策本身。

### 11.2 KV Cache 与上下文窗口

- 每层 Cache 首次写入时预分配 `[B, n_kv_heads, context_length, head_dim]` 的 K/V 存储，后续原地写入并只返回已填充的有效前缀。
- Batch Size 与已有 Cache 不一致时立即报错，防止 PyTorch Broadcasting 污染缓存。
- Prompt 超长时仅使用最后 `context_length` 个 Token 参与模型计算，不建立 Cache。
- 生成过程中超过容量时丢弃 Cache，后续对最近的完整上下文窗口重新 Forward。当前采用无 Cache 回退策略，不是滑动缓存重建，也不是无限上下文。

### 11.3 Streaming 与 Batch Generation

三个公开接口复用同一个底层 Generation Loop（`stream_batch_token_ids()`）。Streaming 采用 UTF-8 增量解码，避免多字节字符被拆开时出现不必要的乱码。

```text
Same Prompt → Single Prefill → Sampling → Cache Replication
             → Batch Decode [B, 1] → Sampling → ... → B answers
```

Cache Replication 在首次需要 Batch Decode 时进行，复制有效前缀到各样本独立的可写存储。已停止的样本不再参与采样，但使用 EOS 占位维持固定 Batch 的长度同步；所有样本结束后退出。当前 `generate_batch()` 仅支持同一 Prompt 生成多个候选答案，不支持不同用户的多 Prompt 调度或 Continuous Batching。

### 11.4 Python API

在项目根目录的 Python 脚本中：

```python
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference04_engine import InferenceEngine

config = InferenceConfig(
    checkpoint_path="outputs/checkpoints_scaling_2000/checkpoint_step_2000.pt",
    tokenizer_path="outputs/tokenizer.json",
    max_new_tokens=100,
    temperature=0.8,
    top_k=40,
    seed=42,
    use_kv_cache=True,
)
engine = InferenceEngine(config)
prompt = "Once upon a time"

# 一次性生成文本，默认包含 Prompt
print(engine.generate(prompt))

# 流式生成，默认只返回新文本
for chunk in engine.stream(prompt):
    print(chunk, end="", flush=True)
print()

# 对同一个 Prompt 并行生成三个候选答案
answers = engine.generate_batch(prompt, num_samples=3, include_prompt=False)
for i, answer in enumerate(answers, start=1):
    print(f"Answer {i}: {answer}")

# Greedy 或关闭 KV Cache
print(engine.generate(prompt, greedy=True, use_kv_cache=False))
```

| 参数 | 含义 |
| --- | --- |
| `max_new_tokens` | 最多生成的新 Token 数 |
| `greedy` | True 时选择最大 Logit 对应 Token |
| `temperature` | 随机采样的温度 |
| `top_k` | 限制采样候选数量，None 表示关闭 Top-K |
| `seed` | 随机种子；None 表示使用非固定种子 |
| `stop_at_eos` | 是否允许 EOS 并将其作为停止条件 |
| `include_prompt` | 返回文本是否包含输入 Prompt |
| `use_kv_cache` | 是否启用 KV Cache |
| `num_samples` | 同 Prompt 的生成候选数量（仅 Batch 接口） |

当前训练语料使用 BOS 作为文档边界，因此默认 `stop_at_eos=False`，且禁止生成特殊 Token。开启 EOS 停止需要词表存在对应特殊 Token；即使存在，也不代表模型已经学会合理结束回答。相同 Seed 用于复现相同设置的实验，不保证不同 Batch Size、设备或算法得到完全相同的随机采样序列。

## 12. 产物与维护规则

| 路径 | 产物 |
| --- | --- |
| `datasets/downloads/source_manifest.json` | 下载语料清单 |
| `outputs/tokenizer.json` | BPE Tokenizer |
| `outputs/data_trial/v001/` | 试跑 Dataset 版本 |
| `outputs/checkpoints_trial/` | Smoke Training Checkpoint |
| `outputs/checkpoints_resume_trial/` | Resume Training Checkpoint |
| `outputs/checkpoints_learning_trial/` | 500 步训练 Checkpoint |
| `outputs/checkpoints_scaling_1000/` | 1000 步训练 Checkpoint |
| `outputs/checkpoints_scaling_2000/` | 2000 步训练 Checkpoint |
| `outputs/generation_comparison.txt` | 生成对比 |
| `outputs/generation_evaluation/` | 定量与生成质量评估 |

不要混用不同 Tokenizer、Dataset 和 Checkpoint；发布后的 Dataset 版本不应覆盖。若重新训练 Tokenizer，应重新编码数据并建立匹配的新模型训练任务。仅修改推理设置或本次 Corpus 解耦，不需要重训模型。

建议本地忽略大型语料、训练产物及虚拟环境，避免将其误提交到 Git（当前 `.gitignore` 已包含 `/datasets/`、`/outputs/` 和 `/.pytest_cache/`）。

## 13. 历史架构调整与当前路径维护

- 将语料配置、数据源解析、Reader 与 Split 从 Step02 迁入 `Step00_corpus/`，保留原实现。
- Step01 的 `train_tokenizer(config, documents, output_path)` 不再依赖 Step02，真实语料训练交给 Workflow。
- Step02 通过 `DataConfig.tokenizer_path` 指定词表，保留原有数据版本与索引逻辑。
- KV Cache 位于 Step03 的 `component06_kv_cache.py`，Step05 负责缓存使用策略。
- 包发现包含 `Step00_corpus*`、`Workflows*`，同步当前 Step05 推理目录名称；不调整模型、训练和推理算法。

0930 版本已经完成语料迁移和 Step02 文件重编号。20261125_193846 版本按 Phase 重组 Workflows 与 Development Notes；此前路径维护修正 ROOT 层级、续训子进程模块路径及文档链接；211951 后的维护修正两处测试父目录层级，并同步 YAML 依赖声明及文档，不调整 Step00–05 算法或测试逻辑。已有匹配的 Tokenizer、Dataset 和 Checkpoint 不需要仅因目录迁移而重新生成。

## 14. 后续开发计划

Phase A 已完成验收与版本冻结。Phase B 设置三组正式系统级 Benchmark：EXP001（自研 104.03M，对标 MiniMind2 104M；16 层、词表 6400、FFN 2048、`pretrain_hq.jsonl`、Context Length 512、候选训练预算约 0.702B Tokens）、EXP002（自研 184.83M，对标 sh-lee Nanochat d12 185.60M；词表 65536、FFN 4096、目标训练 3.712B Tokens）和 EXP003（自研 560.71M，对标 2025 年经典 d20 561M；20 层、1280 hidden size、10 Q / 2 KV、FFN 5184、词表 65536、T=2048、候选 11.220B Tokens）。取消经典 d32。模型、语料、Tokenizer 与训练预算以 B00 和后续实验设计为准，不将三组结果解释为单独参数量的因果效应。

- [Project Roadmap](Development_Notes/Project_Roadmap.md)
- [Phase B — B00 Overview](Development_Notes/Phase_B_Base_Model_Scaling/B00_overview.md)
- [Phase B — B01 Model Capability Target](Development_Notes/Phase_B_Base_Model_Scaling/B01_model_capability_target.md)
- [B02 Hardware & Compute Budget](Development_Notes/Phase_B_Base_Model_Scaling/B02_hardware_compute_budget.md)
- [B03 Corpus Selection](Development_Notes/Phase_B_Base_Model_Scaling/B03_corpus_selection.md)
- [B04 Tokenizer Design](Development_Notes/Phase_B_Base_Model_Scaling/B04_tokenizer_design.md)
- [B05 Model Scaling](Development_Notes/Phase_B_Base_Model_Scaling/B05_model_scaling.md)
- [B06 Distributed Training](Development_Notes/Phase_B_Base_Model_Scaling/B06_training_configuration.md)
- [EXP003 历史参考报告](https://huggingface.co/richardprobe/nanochat/blob/main/README.md)（社区复现报告，Base 权重来源待锁定）。
- [EXP002 参考模型（社区 Nanochat Base）](https://huggingface.co/sh-lee/nanochat-d12-base)；权重下载加载、评估复现及预算可行性待核验。

B07-A 正式语料、BPE 与 Dataset 已验收并冻结证据。剩余工作统一归入 B07-B All-in-One；参见 [当前验收手册](README_Final_Training_Readiness.md)。不重复数据准备。

B05 本地复验（项目根目录）：

```powershell
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv run --no-sync python -m pytest Test -q
```

锁检查失败时先排查原因；仅在 MacBook 经明确决策更新依赖锁。当前发布的完整回归仍待执行。

后续为 Phase C SFT、Phase D Chat Pipeline、Phase E Model Evaluation、可选 Phase F Deployment。

当前项目是 Base Model 的预训练与文本续写框架，尚未实现 SFT、Chat Template、指令对齐、多轮对话管理、HTTP 服务、Multi-Prompt Batching、Continuous Batching；已支持原生 DDP 短测，并已实现多卡 Checkpoint；正式分布式长程训练尚未启动。

## 15. 参考项目

- [Stanford CS336: Language Modeling from Scratch](https://stanford-cs336.github.io/)
- [Nanochat](https://github.com/karpathy/nanochat)
- [PyTorch](https://pytorch.org/)
- [tiktoken](https://github.com/openai/tiktoken)
- [ClimbMix 数据源](https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle)

本 README 以当前项目代码为准；参考项目用于理解设计思路，并不意味着本项目已实现其全部功能。

B06 正式训练候选采用 BF16 AMP（FP32 主权重、梯度与优化器持久状态），FP32 保留为默认代码路径及对照，PyTorch Native DDP 与 Muon + AdamW。可选性能开关与验证命令见 B06 文档。云端候选为单节点 4 × RTX PRO 6000 Blackwell 96GB 或 4 × H100 80GB；DP=4、PP=TP=1，实际硬件与超参数由 B07-B Cloud Pilot 冻结。B06.5–B06.9（FSDP2/DCP、ZeRO、TP、PP、3D）暂缓，不作为 B07/B08 前置条件。保留现有 DeviceMesh 与编号式并行模块。B06.4 已支持 DDP 保存/恢复，真实多卡验收及正式长程预训练尚未进行；B06.10 专项验证已交付，用户 Windows 177 passed、1 deselected（Triton），云端验收待完成；B06.11 / B06.12 已交付，待用户本地复验。


## 开发记录与验收跟踪

- [Development Log](Development_Notes/Development_Log.md)：按时间记录实际开发、决策与历史验证证据。
- [Pending Verification](Development_Notes/Pending_Verification.md)：本地验收、云端四卡验证、正式训练门槛。
- [B06 总体设计及子阶段索引](Development_Notes/Phase_B_Base_Model_Scaling/B06_training_configuration.md)：原设计保留，独立学习笔记与待开发模板从索引进入。

当前无本地多卡环境，真实多 GPU 验收留到 B07-B；记录实现状态和实测结果时分别标注。

### B06.11 训练监控

正式预训练默认在 `checkpoint_dir/training_metrics.csv` 记录训练、验证及会话汇总；配置 `log_csv=False` 且 `wandb_project=None` 可关闭。`eval_batch_size=None` 保持旧行为。新实验使用独立目录，恢复时按 checkpoint 步数回滚日志。可选 WandB 不修改依赖锁，需自行准备兼容 SDK。详见 [B06.11 学习笔记](Development_Notes/Phase_B_Base_Model_Scaling/B06_Training_System/B06_11_training_monitoring.md)。


### B06.12 统一实验入口（已交付，待用户复验）

从项目根目录解析四卡 EXP002 候选预算，无需 GPU 或数据：

```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment --config Experiment_Settings/pretraining_configures/exp002_nanochat_185m.yaml --mode formal --run-id plan --world-size 4 --dry-run
```

正式预算以 `budget.target_tokens` 为权威；三组均使用冻结数据对应候选预算，最终以 GPU 验收后人工冻结的配置为准。Pilot 需显式步数。实际运行使用独立 Run 目录与已准备 Dataset/Tokenizer；正式模式需 `--confirm-formal`，待 B07-B 验收及配置冻结后使用。严格续训使用同一 Run 最新 checkpoint；不改变训练算法。见 [B06.12 学习笔记](Development_Notes/Phase_B_Base_Model_Scaling/B06_Training_System/B06_12_training_workflow.md) 和 [Special Token Protocol](Development_Notes/References/Special_Token_Protocol.md)。


## B06 收尾与 B07-A：历史复现入口（非当前必跑任务）

- [B06 Final Hardening](Development_Notes/Phase_B_Base_Model_Scaling/B06_Training_System/B06_13_final_hardening.md)：Checkpoint 保留、配置校验、Rank 0 异常、词表快照、实验状态。
- [B07-A / Cloud Readiness 实施手册](Development_Notes/Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)：统一 YAML 数据准备、精确全文审计、单设备暂停/恢复/推理、云端预算及环境门槛。

先复制 `Experiment_Settings/pretraining_configures/local_pilot_tiny.yaml`，填写真实小语料路径；然后执行：

```powershell
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb09_local_pilot.py -v
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow06_local_pilot --config outputs/local_pilot.yaml --prepared-dir outputs/prepared/local_pilot_v001 --run-id pilot_001 --steps 4 --pause-step 2 --device cpu
```

这不是正式模型训练；真实多卡测试仍在 B07-B。正式数据准备使用 workflow05；云端预算/环境检查使用 workflow07。详见实施手册。不要跳过云端验收直接执行 formal。

### B07 数据来源与 Dataset 向量化更新

当前 Stage00 Minimal 使用本地路径或显式 `repo_id / revision / files`（文件名到 SHA256 的映射），统一使用 `huggingface_hub.snapshot_download()`，官方源网络失败后回退 HF-Mirror。旧 HTTP 和自定义 `hf://` 下载输入已移除。索引构建使用 NumPy cumsum/searchsorted，样本读取使用 concatenate/from_numpy，旧索引及 X/Y 语义不变。安装方式、EXP001 示例及验收步骤见 [B07 手册](Development_Notes/Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。

## 当前发布与同步规则

- MacBook 完成修改、锁定环境回归和源码发布；Windows / Linux 不独立修改源码或依赖锁。
- 同步源码、实验模板、Test、Workflow、文档及冻结证据；不复制 `.venv`、`datasets`、`outputs`、checkpoint 或缓存。
- Git 同步必须包含 Workflow11 依赖的冻结 Evidence ZIP；如采用完整源码 ZIP 同步，解压到新目录并核验身份，避免旧文件残留。
- 本地测试通过不代表目标 GPU 通过；目标验收使用 Workflow11，正式训练使用 Workflow04，B08 必须人工冻结。
- 历史脚本及说明见 [Archive](Archive/B07_A_completed/README.md)，不作为当前执行入口。

## 2026-11-27：Single-Experiment Readiness（最新决策，优先于旧记录）

- 用户报告 MacBook Cleanup/Repair 后 254 passed、0 failed、2 skipped，002240_repaired 发布成功；011502 内容审查与发布清单一致。本补丁尚需重新执行 MacBook 全量验收与发布。
- MacBook 唯一源码维护发布，Linux 云端唯一 GPU 验收训练端；Windows 不再是验收门槛。
- EXP001（104M）采用方案 A 系统级对比，保持自主模型、Tokenizer、Packing、Muon+AdamW、Global Batch 128、Seed 42、原候选预算。仅实测调整计算效率配置。
- 完整备份和迁移 333 项冻结数据。Workflow11 每次显式指定单一 EXP001/002/003，独立搜索、Pilot、Resume、候选配置及报告；取消 EXP003 优先搜索及三组统一放行。
- 先 EXP001 在 2×RTX 4090 48GB 候选环境验收、人工冻结配置、正式训练、质量和产物验收；用户确认通过才启动 EXP002，之后 EXP003。GPU 环境和改装显存稳定性待验证。
- `PASS_PENDING_MANUAL_FREEZE` 只覆盖当前 selected_experiment，非正式授权；`formal_training_authorized=false`。旧三组执行示例及 Windows 验收要求仅为历史。详见 README_Final_Training_Readiness.md 与本轮执行手册。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

Runtime 支持 `training.deterministic: true`；Checkpoint 与 Manifest 绑定计算策略，Benchmark 与 Pilot 统一配置。详见 [B06.14](Development_Notes/Phase_B_Base_Model_Scaling/B06_Training_System/B06_14_training_reproducibility.md)。正式数据模板和历史证据不变。当前以 README_Final_Training_Readiness.md 最新 B06.14 段落及新补丁脚本为执行入口。
