# Phase B — Base Model Scaling：实验总体设计

> 更新日期：2026-11-25
> 状态：实验路线及候选模型配置已确定，尚未开展正式训练。
> 前置阶段：Phase A — Base Pipeline Implementation（已完成）。
> 参考版本：MiniMind3、Nanochat Miniseries v1 d12（2026-01-07）。
> 本文档取代此前 26M/64M、84M/546M、d12 186M/d20 561M 等候选实验路线。

## 1. Phase B 的目的

Phase A 已经证明 Step00–05 可以正确完成 Corpus → Tokenizer → Dataset → GPT → Pretraining → Inference 的完整流程。139,584 参数的验证模型用于工程验收，而非语言能力验收。

Phase B 不再以实现更多模型功能为主要目标，而是使用已经验收的自研系统，在真实语料上训练具备实际语言能力的 Base Model，并与公开项目进行横向对照，为 Phase C 的 SFT 提供基础模型。

核心问题：**在相近参数规模与可比训练条件下，自己的 Tokenizer、GPT、Training Pipeline 和 Inference Pipeline 能达到什么水平？**

实验定位是 System-level Benchmark（系统级对比），不是复刻参考模型，也不是针对单一架构组件的消融实验。

## 2. 正式实验路线

| 实验 | 自研模型 | 参考对象 | 预训练语料 | 目的 |
|---|---|---|---|---|
| EXP000（已完成） | Verification Model，0.14M | 自身工程基线 | WikiText-2 子集 | 证明流水线正确性 |
| EXP001 | MyModel-MiniMind，约 63.91M | MiniMind3，约 64M | MiniMind `pretrain_t2t` | 建立中文为主的语言能力对比基线 |
| EXP002 | MyModel-Nanochat，约 131.35M | Nanochat Miniseries v1 d12，约 135M | FineWeb-Edu | 建立英文为主的语言能力对比基线 |

仅 EXP001、EXP002 是本轮新增正式实验；EXP000 保留为已完成的工程基线。两个实验各自从随机初始化开始，不继承 EXP000 的模型权重，也不默认由 EXP001 继续训练得到 EXP002。

Nanochat 经典 d20、1B+ 以及更多中间规模均不纳入本轮必选范围。只有未来明确提出新目标时，才重新评估扩展需求。

```mermaid
flowchart TD
    A[Phase A: Step00–05 + 0.14M 工程验证] --> B[Phase B: 冻结核心架构与两组实验目标]
    B --> C[EXP001: MiniMind3 对照]
    B --> D[EXP002: Nanochat d12 对照]
    C --> C1[MiniMind 语料 + 自研 BPE 6400]
    D --> D1[FineWeb-Edu + 自研 BPE 32768]
    C1 --> C2[独立 Dataset + 自研 GPT 63.91M]
    D1 --> D2[独立 Dataset + 自研 GPT 131.35M]
    C2 --> C3[Pilot + 正式预训练]
    D2 --> D3[Pilot + 正式预训练]
    C3 --> C4[与 MiniMind3 Base Model 对比]
    D3 --> D4[与 Nanochat d12 Base Model 对比]
    C4 --> E[Base Model Quality Evaluation]
    D4 --> E
    E --> F{是否满足各自能力目标?}
    F -->|否| G[分析数据、训练预算及实现差距]
    G --> B
    F -->|是| H[按目标语言选择合格 Base Model]
    H --> I[Phase C: SFT]
```

## 3. 保持不变与允许调整的内容

| 内容 | 决策 |
|---|---|
| Step00–05 核心模块 | 保留已冻结的独立实现，不为复刻参考项目修改核心算法 |
| Model Architecture | Dense decoder-only GPT、GQA、SwiGLU、RMSNorm、RoPE、QK Norm、Weight Tying |
| Optimizer | 保留自研 Muon + AdamW 训练方案 |
| Tokenizer | 两组分别使用自研 BPE 训练词表，不直接复用官方词表 |
| Model Config / Tokenizer Config / Training Config | 按两组实验分别调整 |
| Corpus / Data Config | 按各自语料、数据划分和 Context Length 组织独立 Dataset |
| Workflows / Experiment_Settings | 增加配置与执行编排，复用核心代码 |
| 评估 | 在核心模型外建立可比的 BPB、生成质量及必要 Benchmark 工作流 |

保持核心架构不变不等于所有超参数保持不变。两组实验允许不同词表、层数、注意力头数、FFN 宽度、训练长度与训练预算。若 Pilot 发现现有实现无法支撑真实规模训练，应先记录具体瓶颈，独立评估修复或性能改进方案，并经回归验证；不把改动默认为本次设计的一部分。

## 4. EXP001 — MiniMind3 对照实验

### 4.1 目的与参考资源

使用 MiniMind3 的预训练语料训练自己的小型中文 Base Model，并在相近参数量下比较语言预测、生成能力、编码效率与训练效率。

- 参考模型：MiniMind3 Dense，标称 64M；只比较 Base Model，不混入经过 SFT 的权重。
- 参考权重候选：[pretrain_768.pth](https://huggingface.co/jingyaogong/minimind-3-pytorch/blob/main/pretrain_768.pth)。
- [官方项目](https://github.com/jingyaogong/minimind)；[模型配置](https://huggingface.co/jingyaogong/minimind-3)；[数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset)。
- 数据：`pretrain_t2t`，具体完整版/子集、文件名、数据 revision、权重对应的数据版本和训练量待 B03/B06 核对。

### 4.2 模型配置

| 参数 | MiniMind3（已选参考配置） | MyModel-MiniMind |
|---|---:|---:|
| Architecture | Dense | Dense |
| `vocab_size` | 6400 | 6400 |
| `d_model` | 768 | 768 |
| `n_layers` | 8 | 8 |
| `n_heads` | 8 | 8 |
| `n_kv_heads` | 4 | 4 |
| `head_dim` | 96 | 96 |
| `d_ff` | 2432 | 2432 |
| MLP | SwiGLU | SwiGLU |
| Attention | GQA | GQA |
| Weight Tying | True | True |
| QK Norm / RMSNorm / RoPE | 官方实现 | 自研实现 |
| Parameters | 约 64M | 63,910,656（理论值） |

### 4.3 训练与验收

目标是尽可能对齐参考模型的实际预训练数据范围和训练量，而不是机械设定 20 Tokens/Parameter。Context Length、有效训练 Token 数、Epoch、截断方式、Padding 和参考权重对应的运行配置待核对。训练自己的词表后必须记录实际 vocabulary size，再核对模型配置。

评价重点：同一独立中文评估文本上的 BPB、固定中文续写 Prompt 的生成质量、自身训练 Loss/PPL 曲线，以及计算资源允许时的效率对比。

## 5. EXP002 — Nanochat d12 对照实验

### 5.1 目的与参考资源

使用 Nanochat 的 FineWeb-Edu 语料训练自研英文 Base Model，在接近 135M 的参数预算下保留自己的 GQA、SwiGLU、Weight Tying，比较两套完整系统的语言能力。

- 参考版本：2026-01-07 Miniseries v1 d12，不使用不断变化的 master 作为实验基准。
- [官方 Miniseries v1 报告](https://github.com/karpathy/nanochat/discussions/420)。
- 同日候选源码：[e8c30c3](https://github.com/karpathy/nanochat/tree/e8c30c3b199b7a9f04016110080537d3c589712d)，尚未证实为该训练运行的精确 Commit。
- [FineWeb-Edu 数据分片候选](https://huggingface.co/datasets/karpathy/fineweb-edu-shuffle)，历史数据 revision、分片、顺序及验证集需与报告核对，不默认与其他 Nanochat 版本的数据完全相同。
- 参考 Base Model checkpoint 的公开可下载性仍待确认。

### 5.2 模型配置

| 参数 | Nanochat d12（所选参考方案） | MyModel-Nanochat |
|---|---:|---:|
| Architecture | Dense | Dense |
| `vocab_size` | 32768 | 32768 |
| `d_model` | 768 | 768 |
| `n_layers` | 12 | 12 |
| `n_heads` | 6 | 6 |
| `n_kv_heads` | 6 | 3 |
| `head_dim` | 128 | 128 |
| `d_ff` | 3072 | 3072 |
| MLP | ReLU² | SwiGLU |
| Attention | MHA | GQA |
| Weight Tying | False | True |
| QK Norm / RMSNorm / RoPE | 官方实现 | 自研实现 |
| Parameters | 约 135M | 131,353,344（理论值） |

保留自研架构后，参数量比标称 135M 低约 2.7%，不为了消除这点差异额外修改 FFN。官方 135M 为标称值，精确参考参数统计仍应与选定历史运行对齐。

### 5.3 训练与验收

按前序核验记录，官方 d12 报告的预算为 1.08B Tokens，Validation BPB 为 0.9825，CORE Score 为 0.1059。以上属于历史报告参考值，正式实验应归档原始报告及指标口径。

候选目标：累计训练 1.08B Tokens，Context Length 2048（在 B03/B06 对齐历史训练设置后确认）。尽量匹配原始数据分布，同时记录实际预测 Token 数、处理字节数和训练计算量。

如果能够获取官方 Base Model，则在同一独立评估文本上重新计算 BPB 并比较生成结果；如果不能获取，不将自己评估出的 BPB 与不同验证集上的官方数值直接视为严格对照。可以引用报告作为历史参考，并注明不可直接复现的部分；是否另行训练官方基准不属于本轮必选任务。

## 6. 两个自研模型的参数量推导

按目前可读取的 `20261125_142809` 源码，使用无 Bias 的 GQA、SwiGLU、共享 Embedding/LM Head、每层两个可学习 RMSNorm、最终一个 RMSNorm；QK Norm 无可学习缩放参数，关闭两个可选 Residual Optimization。

令 V 为词表大小、D 为隐藏维度、L 为层数、F 为 FFN 宽度、r 为 KV Heads / Query Heads。

- Embedding + LM Head：V × D（Weight Tying 只计一次）。
- Attention：L × (2D² + 2rD²)。
- SwiGLU：L × 3DF。
- RMSNorm：(2L + 1) × D。

| 参数组成 | EXP001 | EXP002 |
|---|---:|---:|
| Embedding / LM Head | 4,915,200 | 25,165,824 |
| Attention | 14,155,776 | 21,233,664 |
| MLP | 44,826,624 | 84,934,656 |
| RMSNorm | 13,056 | 19,200 |
| **Total** | **63,910,656** | **131,353,344** |

公式仅适用于上述配置。本次文档以读取到的旧版模型源码计算，不冒充最新 `20261125_161919` 冻结版上的运行验证；B05 应以实际冻结源码及 `sum(p.numel() for p in model.parameters() if p.requires_grad)` 重新确认最终参数量。

## 7. 对照实验的公平性原则

两组实验是各自与参考对象的横向比较，不是将 EXP001 和 EXP002 直接作为控制变量的 Scaling Laws 实验。语言、语料、Tokenizer、架构配置、训练预算均可能不同，不能将两者差异简单归因于模型规模。

| 指标 | 如何比较 |
|---|---|
| Parameter Count | 同一统计口径；共享参数只计一次 |
| Tokenizer Compression | 固定原始文本，记录 UTF-8 字节数与编码 Token 数 |
| Training Loss / Validation PPL | 观察单模型趋势；不同 Tokenizer 的 PPL 不直接横比 |
| BPB | 使用相同原始文本、统一边界/特殊 Token 处理及预测覆盖口径 |
| Generation Quality | 固定未见 Prompt、停止规则、采样协议、随机种子及输出限制 |
| CORE | Nanochat 对照组使用相同任务、数据版本、few-shot 设置及归一化方式；MiniMind 中文组另定匹配任务 |
| Training Budget | 同时记录有效预测 Token 数、数据字节量、优化器更新次数、训练 FLOPs |
| Training Efficiency | 记录硬件、精度、Batch、实际吞吐、耗时与是否含评估；不同硬件速度不归因为架构优势 |

BPB = 参与评分的总负对数似然（自然对数） / (ln(2) × 对应原始 UTF-8 字节数)。排除不对应原文的特殊标记评分及其字节数，确保分子和分母覆盖同一文本内容。评估文本应独立于训练语料；尽可能检查参考模型数据污染，无法确认时记录限制。

相近总参数量与相同 Token 预算并不保证相同 FLOPs 或相同原始数据覆盖，因此结果只能支持整体系统对比，不自动证明 GQA、SwiGLU 或 Muon 优于参考组件。

## 8. Phase B 实施顺序及前因后果

| 编号 | 任务 | 前因与目的 | 输出 / 完成条件 | 状态 |
|---|---|---|---|---|
| B00 | Overview | 确定为何做两组实验，避免无目的 Scaling | 本文档及更新后的 Roadmap | 路线已确定 |
| B01 | Model Capability Target | 先明确能力和参考版本，才能选择匹配数据和指标 | 中文/英文目标、参考对象、评估协议及成功标准 | 下一步 |
| B02 | Hardware & Compute Budget | 目标规模已确定，计算预算用于实施而非随意改变规模 | 资源、吞吐估算、正式训练可行性 | 待实施 |
| B03 | Corpus Selection | 语料决定语言能力与可比性 | 数据 revision、分片、划分、格式及身份记录 | 待实施 |
| B04 | Tokenizer Design | 原文需先转换成各模型可理解的 Token IDs | 两份独立 BPE、词表实际大小、编码效率 | 待实施 |
| B05 | Model Scaling | 词表与 Context Length 决定部分模型参数及训练接口 | 两份最终 Model Config、实际参数统计 | 候选配置已确定 |
| B06 | Training Configuration | 有效训练量和优化策略决定学习过程 | Token Budget、Batch、LR、精度、Seed、Checkpoint 策略 | 待实施 |
| B07 | Pilot Training | 工程验证不等于真实规模稳定性 | 各实验短跑、显存/吞吐、Loss、续训和推理检查 | 待实施 |
| B08 | Base Model Pretraining | Pilot 通过后才投入正式训练 | 两组独立 Base Model Checkpoint、训练日志 | 待实施 |
| B09 | Model Quality Evaluation | 完成训练不代表语言能力达标 | 两组对比报告、能力边界、SFT 候选模型决策 | 待实施 |

B01–B06 是设计准备阶段，可按依赖关系交叉推进；B07 是正式训练前的验收门槛。B08 可按可用资源分别执行两组实验，B09 既需要训练中的定期验证，也需要完成后的独立评估。

## 9. 文件组织与实验产物

建议目录（尚未创建全部文件，不表示已完成目录迁移）：

```text
Experiment_Settings/
└── pretraining/
    ├── exp001_minimind_64m.py
    └── exp002_nanochat_131m.py
Workflows/
└── Phase_B_Base_Model_Scaling/
    ├── workflow01_train_tokenizer.py
    ├── workflow02_prepare_dataset.py
    ├── workflow03_pilot_training.py
    ├── workflow04_pretrain.py
    └── workflow05_evaluate_model.py
Development_Notes/
├── Project_Roadmap.md
└── Phase_B_Base_Model_Scaling/
    ├── B00_overview.md
    ├── B01_model_capability_target.md
    ├── B02_hardware_compute_budget.md
    ├── B03_corpus_selection.md
    ├── B04_tokenizer_design.md
    ├── B05_model_scaling.md
    ├── B06_training_configuration.md
    ├── B07_pilot_training.md
    ├── B08_base_model_pretraining.md
    ├── B09_model_quality_evaluation.md
    └── Experiments/
        ├── EXP000_verification_baseline.md
        ├── EXP001_minimind_64m.md
        └── EXP002_nanochat_131m.md
```

Workflow 按任务复用，使用不同实验配置执行，不复制两套核心实现。每组独立保存 Tokenizer、Dataset 版本、Model Config、Training Config、训练日志、Checkpoint、评估结果及参考模型身份。每次正式 Run 使用独立产物目录；EXP001 与 EXP002 不共享不兼容的词表、索引或 Checkpoint。

## 10. Phase B 完成标准与下一阶段

- 两组正式实验完成可追溯的从零训练，核心训练、保存、续训及推理行为通过相应验收。
- 分别建立语言能力与参考项目差距的实测报告；对于不可获取的参考权重或数据，明确报告对比限制。
- 依据 B01 预先确定的能力目标，至少有一个合格的 Base Model 可以进入 SFT；不强制要求所有指标超过参考模型。
- 如果某组未达标，记录原因、结果和下一步决策，不用更换评估标准掩盖差距。
- Phase C 依据目标语言及能力选择 Base Model；不默认两个模型都必须进行 SFT，也不默认英文 131M 比中文 64M 更适合所有任务。

**当前下一步：B01 — Model Capability Target。** 锁定参考对象、能力边界、公开权重及评估协议，再进入语料、Tokenizer 和训练配置的细化。本文不宣布训练已经完成，也不确认尚未取得的参考权重、数据 revision 或官方精确训练预算。
