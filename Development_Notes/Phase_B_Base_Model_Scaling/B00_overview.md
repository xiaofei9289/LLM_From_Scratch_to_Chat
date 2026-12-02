# Phase B — Base Model Scaling：实验总体设计

## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

EXP001 B08 已完成 10705/10705 steps；共同3480文档 BPB 自研0.823391593 / 参考0.836429926，非受控消融、非通用能力优越结论。历史原件保留，不重训。

---

## 历史记录（以下保留原文，不作为当前执行清单）


> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 更新：** EXP001 B08/B09 自动评估、C01–C07 技术验收及 C08 正式 SFT 18262/18262 已完成；操作者已批准 C08，原 B09 归档中的 `HUMAN_GATE_PENDING` 与未填写的盲评表保持原样，不补造 G3 评分或阈值。C09/D06 尚待正式评估；EXP002/003 独立授权。以下原记录、命令与待办仅为当时历史状态，当前行动见 [路线图](../Project_Roadmap.md)、[待验收清单](../Pending_Verification.md) 及 [C09](../Phase_C_SFT/C09_sft_evaluation.md)。


> **当前状态（2026-11-27，以最新证据为准）：** EXP001 B08 已完成，B09 自动评估与最终权重独立备份回验有归档；B09 人工质量门槛尚未通过。Phase C D++ 已完成 macOS/Linux CPU 及真实 EXP001 双 GPU 短程技术验收，状态 `C01_C07_PILOT_TECHNICAL_PASS_C08_REVIEW_PENDING`。建议阶段性冻结核心实现，C08 正式 SFT 未授权；EXP002/003 不继承本次验收。以下旧状态、待办和提交记录保留为历史快照。详见最新验收记录与 Phase C 一键验收笔记。

> **下列旧状态说明为历史记录，不是当前执行门槛。**

> **2026-11-27 最新补充（D++ 候选交付）：** 用户报告 EXP001 正式预训练已完成；此前 RUNNING/Step10 是历史最后日志。B08 最终产物、备份、B09 质量评估和人工确认仍待证据。Phase C/D 最小代码候选已交付，非正式 SFT 授权；EXP002/003 仍需独立验收。

> **当前状态（2026-11-27）：** EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

> 更新日期：2026-11-27
> 状态：EXP001 独立归档备份 ARCHIVE_READBACK_PASS，人工授权 AUTHORIZED_BY_OPERATOR，正式预训练已完成（用户报告；原 Step 10/10705 为历史最后日志，最终证据待确认）；EXP002/003 尚未单独验收放行。
> 前置阶段：Phase A — Base Pipeline Implementation（已完成）。
> 参考版本：MiniMind2、sh-lee/nanochat-d12-base（185.60M，社区复现）。
> 本文档采用最终方案 C：MiniMind2 104M 替代 MiniMind3 64M；保留 sh-lee Nanochat d12 对照，原 Miniseries v1 d12 135M / 1.08B 路线仍已取消。2026-11-25 决策更新：新增 EXP003 经典 d20（561M），取消 d32；既有 EXP001/002 不变。
> 本次更新基准：`LLM_From_Scratch_to_Chat_20261125_211951.zip`（保留此前 Step02 跨文档采样修正，采用 YAML 配置与本地/云端分工；实验路线和模型规模不变）。

## 1. Phase B 的目的

Phase A 已经证明 Step00–05 可以正确完成 Corpus → Tokenizer → Dataset → GPT → Pretraining → Inference 的完整流程。139,584 参数的验证模型用于工程验收，而非语言能力验收。

Phase B 不再以实现更多模型功能为主要目标，而是使用已经验收的自研系统，在真实语料上训练具备实际语言能力的 Base Model，并与公开项目进行横向对照，为 Phase C 的 SFT 提供基础模型。

核心问题：**在相近参数规模与可比训练条件下，自己的 Tokenizer、GPT、Training Pipeline 和 Inference Pipeline 能达到什么水平？**

实验定位是 System-level Benchmark（系统级对比），不是复刻参考模型，也不是针对单一架构组件的消融实验。

## 2. 正式实验路线

| 实验 | 自研模型 | 参考对象 | 预训练语料 | 目的 |
|---|---|---|---|---|
| EXP000（已完成） | Verification Model，0.14M | 自身工程基线 | WikiText-2 子集 | 证明流水线正确性 |
| EXP001 | MyModel-MiniMind，约 104.03M | MiniMind2，约 104M | MiniMind `pretrain_hq.jsonl` | 建立中文为主的语言能力对比基线 |
| EXP002 | MyModel-Nanochat，约 184.83M | sh-lee Nanochat d12，约 185.60M | FineWeb-Edu | 建立英文为主的语言能力对比基线 |
| EXP003 | MyModel-Nanochat-d20，约 560.71M | 经典 Nanochat d20，约 561M | FineWeb-Edu（历史分片待核验） | 更大规模英文 Base Model 系统级对照 |

EXP001、EXP002、EXP003 为三组正式实验；EXP000 保留为工程基线。三组均独立随机初始化，不继承前一模型权重。

经典 d32（1.879B）已取消，不增加第四组或其他中间规模。

```mermaid
flowchart TD
    A[Phase A: Step00–05 + 0.14M 工程验证] --> B[Phase B: 冻结核心架构与三组实验目标]
    B --> C[EXP001: MiniMind2 对照]
    B --> D[EXP002: Nanochat d12 对照]
    B --> X[EXP003: 经典 d20 对照]
    X --> X1[FineWeb-Edu + 自研 BPE 65536]
    X1 --> X2[独立 Dataset + 自研 GPT 560.71M]
    X2 --> X3[Pilot + 正式预训练]
    X3 --> X4[与经典 d20 Base Model 对比]
    X4 --> E
    C --> C1[MiniMind 语料 + 自研 BPE 6400]
    D --> D1[FineWeb-Edu + 自研 BPE 65536]
    C1 --> C2[独立 Dataset + 自研 GPT 104.03M]
    D1 --> D2[独立 Dataset + 自研 GPT 184.83M]
    C2 --> C3[Pilot + 正式预训练]
    D2 --> D3[Pilot + 正式预训练]
    C3 --> C4[与 MiniMind2 Base Model 对比]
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
| Step00–05 核心模块 | 保留已冻结的核心算法；B06 独立适配并行训练，不覆盖 Phase A 冻结 Tag |
| Model Architecture | Dense decoder-only GPT、GQA、SwiGLU、RMSNorm、RoPE、QK Norm、Weight Tying |
| Optimizer | 保留自研 Muon + AdamW 训练方案 |
| Tokenizer | 三组分别使用自研 BPE 训练词表，不直接复用官方词表 |
| Model Config / Tokenizer Config / Training Config | 按三组实验分别调整 |
| Corpus / Data Config | 按各自语料、数据划分和 Context Length 组织独立 Dataset |
| Workflows / Experiment_Settings | 增加配置与执行编排，复用核心代码 |
| 评估 | 在核心模型外建立可比的 BPB、生成质量及必要 Benchmark 工作流 |

保持核心架构不变不等于所有超参数保持不变。三组实验允许不同词表、层数、注意力头数、FFN 宽度、训练长度与训练预算。若 Pilot 发现现有实现无法支撑真实规模训练，应先记录具体瓶颈，独立评估修复或性能改进方案，并经回归验证；不把改动默认为本次设计的一部分。

## 4. EXP001 — MiniMind2 对照实验

### 4.1 目的与参考资源

采用 MiniMind2 的传统 SwiGLU 参数预算（FFN = 8/3 × hidden size = 2048），保留自研核心架构。使用其预训练语料训练自己的中文 Base Model，并在相近参数量下比较语言预测、生成能力、编码效率与训练效率。

- 参考模型：MiniMind2 Dense，标称 104M；只比较 Base Model，不混入经过 SFT 的权重。
- 参考权重候选：[pretrain_768.pth](https://huggingface.co/jingyaogong/MiniMind2-Pytorch/blob/3ae695f97f30e1ec3feef26eafd8b8d5b594e315/pretrain_768.pth)。
- [官方项目](https://github.com/jingyaogong/minimind)；[模型配置](https://huggingface.co/jingyaogong/MiniMind2/blob/main/config.json)；[数据集](https://huggingface.co/datasets/jingyaogong/minimind_dataset)。
- 数据：`pretrain_hq.jsonl`。据 [MiniMind2 版本说明](https://huggingface.co/jingyaogong/MiniMind2/blob/main/README.md)，该预训练文件约 1.6GB，以短中文文本为主，原文字符长度通常小于 512；公开的约 4B Tokens 为系列多阶段训练的总体描述，不能作为该 Base Checkpoint 的预训练预算。数据文件实际可下载 revision、哈希、权重对应的历史源码及训练量待 B03/B06 核对。

### 4.2 模型配置

| 参数 | MiniMind2（已选参考配置） | MyModel-MiniMind |
|---|---:|---:|
| Architecture | Dense | Dense |
| `vocab_size` | 6400 | 6400 |
| `context_length` | 实际预训练长度待核实 | 512（候选） |
| `d_model` | 768 | 768 |
| `n_layers` | 16 | 16 |
| `n_heads` | 8 | 8 |
| `n_kv_heads` | 2 | 2 |
| `head_dim` | 96 | 96 |
| `d_ff` | 2048 | 2048 |
| FFN Expansion Ratio | 8/3 | 8/3 |
| MLP | SwiGLU | SwiGLU |
| Attention | GQA | GQA |
| Weight Tying | True | True |
| QK Norm | 参考历史实现待核对 | 自研实现 |
| RMSNorm / RoPE | 官方实现 | 自研实现 |
| Parameters | 约 104M | 104,030,976（理论值） |

### 4.3 训练与验收

目标是尽可能对齐参考模型的实际预训练数据范围和训练量，而不是机械设定 20 Tokens/Parameter。自研 Context Length 暂定 512；参考模型配置中的最大位置长度 32768 不等于历史预训练长度。有效训练 Token 数、Epoch、截断方式、Padding 和参考权重对应的运行配置待核对。训练自己的词表后必须记录实际 vocabulary size，再核对模型配置。

**短文档与训练样本构建：** 当前 Step02 已支持跨文档采样，不要求单篇文档达到 `context_length + 1` 个 Tokens。具体流程如下：

- `data07_prepare_dataset.py` 调用 `data01_preparation.py` 分批编码非空文档，为每篇文档添加 BOS（当前入口未添加 EOS），分别写入 Train / Val 的二进制语料。
- `data04_index_builder.py` 依据 Document Index 的文档顺序建立逻辑 Token Stream，按全局 Token 位置构建 Sample Index；若该顺序下共有 N 个 Tokens、Context Length 为 T，则完整样本数为 `(N - 1) // T`（N 至少为 T + 1 时）。
- `data05_get_dataset.py` 根据 Sample Index 跨文档读取 T + 1 个 Tokens，并通过一位错位构造长度均为 T 的 X / Y。文档边界的 BOS 不等于 Attention 隔离；当前采样不为每篇文档单独重置上下文。

例如，三篇编码后各有 200 Tokens 的文档，按索引顺序形成 600 Tokens 的逻辑序列。当 T = 512 时，可构造 1 个完整训练样本（513 Tokens，X 为第 1–512 个 Tokens，Y 为第 2–513 个 Tokens）。剩余 87 个 Token 不能单独组成下一个完整样本。短文档不会仅因长度不足 513 Tokens 而被丢弃。

B03/B04 仍须检查实际编码后的文档长度分布、BOS/EOS 处理、各 split 的有效 Token 数、样本数与覆盖率，并记录末尾不足一个完整样本的剩余位置、跨文档边界及与参考模型截断/Padding 策略的差异。若利用率不足或边界处理不符合实验目标，先记录并评审数据组织或上下文方案，不默认改变核心实现。

评价重点：同一独立中文评估文本上的 BPB、固定中文续写 Prompt 的生成质量、自身训练 Loss/PPL 曲线，以及计算资源允许时的效率对比。

## 5. EXP002 — Nanochat d12 对照实验

### 5.1 目的与参考资源

选择 [sh-lee/nanochat-d12-base](https://huggingface.co/sh-lee/nanochat-d12-base)（社区使用 Nanochat 实现训练的 Base Model，非 Karpathy 本人发布的权重），替代原 Miniseries v1 d12。选择依据是公开权重、训练配置、源码身份及评价记录较齐全，能够规划直接实测对照，而不只是历史指标引用。

- 源码：Nanochat `d6d86cb`（2025 年 10 月）及发布者提供的 `course_patch.diff`；完整 Commit 和仓库 revision 待锁定。
- 参考文件：`base_checkpoints/d12/model_007080.pt`、`base_checkpoints/d12/meta_007080.json`、`tokenizer/tokenizer.pkl`、`tokenizer/token_bytes.pt`、`course_patch.diff`。
- 训练语料：[karpathy/fineweb-edu-100b-shuffle](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle)；准确 revision、训练及验证分片、文档顺序待 B03 核实。
- 权重许可 MIT；语料需保留 FineWeb-Edu 的归属及适用条款。当前仅核查发布者模型卡，未下载或加载权重、未复评指标。
- 参考模型用对应源码与 Tokenizer 独立加载；不通过自研 Loader 强行加载不同结构的权重。下载后记录完整 revision、文件哈希、配置、评估代码版本，并核验有限 logits 与原生 `scripts.base_eval` 的运行结果。pickle 等序列化文件仅在核验可信来源后加载。

### 5.2 模型配置

| 参数 | sh-lee Nanochat d12 | MyModel-Nanochat |
|---|---:|---:|
| Architecture | Dense | Dense |
| `vocab_size` | 65536 | 65536 |
| `context_length` | 2048 | 2048（候选） |
| `d_model` | 768 | 768 |
| `n_layers` | 12 | 12 |
| `n_heads` | 6 | 6 |
| `n_kv_heads` | 6 | 3 |
| `head_dim` | 128 | 128 |
| `d_ff` | 3072 | 4096 |
| MLP | ReLU² | SwiGLU |
| Attention | MHA | GQA |
| Weight Tying | False | True |
| QK Norm / RMSNorm / RoPE | 参考实现 | 自研实现 |
| Parameters | 185,597,952（发布者记录） | 184,830,720（理论值） |

EXP002 继续采用匹配总参数预算的配置：GQA 和 Weight Tying 减少参数，将部分预算重新分配给 SwiGLU MLP。标准 ReLU² 有两个投影矩阵，SwiGLU 有三个；若 FFN 同为 3072，自研模型约 156.52M；若 MLP 参数量对齐（FFN 2048），自研模型约 128.21M；FFN 4096 时约 184.83M，比参考模型少 767,232 个参数（约 0.41%）。因此不同时强制 MLP 参数量和 FFN Dimension 一致。这是参数分配策略差异，并非单组件消融；总参数量接近不代表计算量或非 Embedding 参数量接近。

### 5.3 训练与验收

| 项目 | 参考训练记录 | 自研候选目标 |
|---|---|---|
| Training Tokens | 3,711,959,040 | 尽量对齐 3,711,959,040 |
| Global Tokens per Step | 524288 | B06 确定 |
| Training Steps | 7080 | 按有效 Token 预算计算 |
| Optimizer | Muon + AdamW | 自研 Muon + AdamW |
| Precision | BF16 | BF16 AMP 候选；FP32 主权重及对照 |
| Hardware / Time | 2 × A100 80GB PCIe，约 3.6 h | 待 B02/B07 实测 |
| Validation BPB | 0.9149 | 同集复评 |
| CORE（22 tasks） | 0.1240 | 对齐该历史源码的评估协议后复评 |

来源：2026-11-25 查阅的上述发布者模型卡；数值是发布者日志记录，不是本项目实测结果。匹配预算是目标而非硬件可行性结论，不直接照搬参考 Batch Size、Steps 或耗时。若预算不可行，先记录并提出修订，不擅自减少训练量或更换模型。相同 Token 数不等于相同原始文本暴露量，记录有效预测位置、累计 UTF-8 字节、计算量与重复暴露。BPB 和 CORE 必须在对应评估协议下比较；历史分数不是新测试集的及格线。直接权重对照是首选，若加载或同集复评失败，先解决或明确降级并记录限制。

### 5.4 EXP003 — 经典 Nanochat d20 对照（新增）

目标：保持自研 GPT 架构，对齐 2025 年经典 d20 的总参数规模，而非复刻原模型。候选：20 layers、D=1280、Q/KV=10/2、head_dim=128、FFN=5184、V=65536、T=2048，SwiGLU、Weight Tying，参数 560,712,960。相比历史报告 560,988,160 少 275,200（约 0.049%）。KV=2 是为 GQA 与 TP=2 整头切分作出的候选设计选择，不是原模型的 KV 配置。

经典路线见 [原始 Nanochat 发布讨论](https://github.com/karpathy/nanochat/discussions/1/)；[2025-10-20 社区复现报告](https://huggingface.co/richardprobe/nanochat/blob/main/README.md) 记录 21,400 steps × 524,288 tokens/step = 11,219,763,200 Tokens。以此作为预算对齐候选，不是已冻结的正式训练量，也不是原作者 checkpoint 身份证明。参考权重必须是历史版本的 Base（非 Mid/SFT/RL）；具体源码 commit、语料 revision、公开 Base 权重及其可加载性仍待锁定。若不可获得，仅做公开记录的间接对照，不冒充直接权重复评。语料采用经典 FineWeb-Edu 路线，独立训练自研 BPE、独立数据身份与 checkpoint。BF16 AMP 候选，FP32 主权重，保留 Muon + AdamW，正式主线为 Native DDP（不分片）。详见 B03–B06。

## 6. 自研模型的参数量推导

按 `LLM_From_Scratch_to_Chat_20261125_204148.zip` 中的源码，使用无 Bias 的 GQA、SwiGLU、共享 Embedding/LM Head、每层两个可学习 RMSNorm、最终一个 RMSNorm；QK Norm 无可学习缩放参数，关闭两个可选 Residual Optimization。

令 V 为词表大小、D 为隐藏维度、L 为层数、F 为 FFN 宽度、r 为 KV Heads / Query Heads。

- Embedding + LM Head：V × D（Weight Tying 只计一次）。
- Attention：L × (2D² + 2rD²)。
- SwiGLU：L × 3DF。
- RMSNorm：(2L + 1) × D。

| 参数组成 | EXP001 | EXP002 | EXP003 — Classic d20 |
|---|---:|---:|---:|
| Embedding / LM Head | 4,915,200 | 50,331,648 | 83,886,080 |
| Attention | 23,592,960 | 21,233,664 | 78,643,200 |
| MLP | 75,497,472 | 113,246,208 | 398,131,200 |
| RMSNorm | 25,344 | 19,200 | 52,480 |
| **Total** | **104,030,976** | **184,830,720** | **560,712,960** |

公式仅适用于上述配置；此前对当前候选配置进行验证时，从源码归档解包，在 PyTorch 2.10.0+cpu 的 meta device 上按 EXP001 context=512、EXP002 context=2048 实例化两份 GPT，使用默认 norm_eps、rope_theta、qk_norm_scale 并关闭可选残差优化，参数统计与表中完全一致（不分配实际模型权重，不代表训练可行性）。B05 仍应以实际训练词表、配置及 `sum(p.numel() for p in model.parameters() if p.requires_grad)` 重新确认最终参数量。

## 7. 对照实验的公平性原则

三组实验各自与参考对象横向比较，不是严格控制变量的 Scaling Laws 实验。语言、语料、Tokenizer、架构配置、训练预算均可能不同，不能将各组差异简单归因于模型规模。

| 指标 | 如何比较 |
|---|---|
| Parameter Count | 同一统计口径；共享参数只计一次 |
| Tokenizer Compression | 固定原始文本，记录 UTF-8 字节数与编码 Token 数 |
| Training Loss / Validation PPL | 观察单模型趋势；不同 Tokenizer 的 PPL 不直接横比 |
| BPB | 使用相同原始文本、统一边界/特殊 Token 处理及预测覆盖口径 |
| Generation Quality | 固定未见 Prompt、停止规则、采样协议、随机种子及输出限制 |
| CORE | Nanochat 对照组使用 d6d86cb 对应评估实现、相同任务、数据版本、few-shot 设置及归一化方式；MiniMind 中文组另定匹配任务 |
| Training Budget | 同时记录有效预测 Token 数、数据字节量、优化器更新次数、训练 FLOPs |
| Training Efficiency | 记录硬件、精度、Batch、实际吞吐、耗时与是否含评估；不同硬件速度不归因为架构优势 |

BPB = 参与评分的总负对数似然（自然对数） / (ln(2) × 对应原始 UTF-8 字节数)。排除不对应原文的特殊标记评分及其字节数，确保分子和分母覆盖同一文本内容。评估文本应独立于训练语料；尽可能检查参考模型数据污染，无法确认时记录限制。

相近总参数量与相同 Token 预算并不保证相同 FLOPs 或相同原始数据覆盖，因此结果只能支持整体系统对比，不自动证明 GQA、SwiGLU 或 Muon 优于参考组件。

## 8. Phase B 实施顺序及前因后果

| 编号 | 任务 | 前因与目的 | 输出 / 完成条件 | 状态 |
|---|---|---|---|---|
| B00 | Overview | 确定为何做三组实验，避免无目的 Scaling | 本文档及更新后的 Roadmap | 路线已确定 |
| B01 | Model Capability Target | 先明确能力和参考版本，才能选择匹配数据和指标 | 中文/英文目标、参考对象、评估协议及成功标准 | 设计文档已整理，具体协议待冻结 |
| B02 | Hardware & Compute Budget | 目标规模已确定，计算预算用于实施而非随意改变规模 | 资源、吞吐估算、正式训练可行性 | 设计完成，待云端实测 |
| B03 | Corpus Selection | 语料决定语言能力与可比性 | 数据 revision、分片、划分、格式及身份记录 | 设计完成，完整准备留到云端 |
| B04 | Tokenizer Design | 原文需先转换成各模型可理解的 Token IDs | 三份独立 BPE、词表实际大小、编码效率 | 设计完成，正式训练留到云端 |
| B05 | Model Scaling | 词表与 Context Length 决定部分模型参数及训练接口 | 三份最终 Model Config、实际参数统计 | YAML 候选已实现，待本地复验及云端词表核验 |
| B06 | Distributed Training Architecture & Configuration | 有效训练量和优化策略决定学习过程 | Native DDP、FP32/BF16 AMP、Batch、LR、Checkpoint、监控与验证；B06.5–B06.9 暂缓 | B06.1–4 已实现，B06.10 用户本地回归通过（177 passed、1 deselected），真实 GPU 验收待完成；B06.11 / B06.12 已交付，下一步 B07-A（本地复验后） |
| B07 | Pilot Training | 工程验证不等于真实规模稳定性 | B07-A 本地功能验证；B07-B 云端真实规模短跑、显存/吞吐、Loss、续训和推理检查 | 待实施 |
| B08 | Base Model Pretraining | Pilot 通过后才投入正式训练 | 三组独立 Base Model Checkpoint、训练日志 | 待实施 |
| B09 | Model Quality Evaluation | 完成训练不代表语言能力达标 | 三组对比报告、能力边界、SFT 候选模型决策 | 待实施 |

2026-11-26 路线调整：三组正式实验以单节点四卡 Native DDP 为候选（4 × RTX PRO 6000 Blackwell 96GB 或 4 × H100 80GB，DP=4、PP=TP=1）。B06.5–B06.9 暂缓，不作为 B07/B08 门槛；实际硬件、Batch 与训练预算仍需 Pilot 确认。

B01–B06 是设计准备阶段，可按依赖关系交叉推进；B07 是正式训练前的验收门槛。B08 可按可用资源分别执行三组实验，B09 既需要训练中的定期验证，也需要完成后的独立评估。

### 8.1 本地与云端实施分工

当前本地电脑只负责设计、代码开发和小规模验证：B00–B06 候选配置、B07-A Local Pilot、Cloud Readiness & Git Freeze。完整语料下载/统计/划分、正式 Tokenizer 训练、完整 Dataset Preparation 均暂缓到云端；云端核对实际词表和有效 Token 预算后完成 B07-B，冻结正式配置，再执行 B08/B09。B01 质量阈值在正式训练前校准并冻结。此分工不改变三组实验数量、目标架构或验收标准，也不将设计完成视作正式产物验收通过。

## 9. 文件组织与实验产物

建议目录（尚未创建全部文件，不表示已完成目录迁移）：

```text
Experiment_Settings/
├── config_loader/
│   └── config_loader.py
└── pretraining_configures/
    ├── exp001_minimind_104m.yaml
    ├── exp002_nanochat_185m.yaml
    └── exp003_nanochat_d20_561m.yaml
Test/
├── test_phase_A/
└── test_phase_B/
    └── test_phaseb01_model_configs.py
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
        ├── EXP001_minimind_104m.md
        ├── EXP002_nanochat_185m.md
        └── EXP003_nanochat_d20_561m.md
```

Workflow 按任务复用，使用不同实验配置执行，不复制多套核心实现。每组独立保存 Tokenizer、Dataset 版本、Model Config、Training Config、训练日志、Checkpoint、评估结果及参考模型身份。每次正式 Run 使用独立产物目录；三组不共享不兼容的词表、索引或 Checkpoint。

## 10. Phase B 完成标准与下一阶段

- 三组正式实验完成可追溯的从零训练，核心训练、保存、续训及推理行为通过相应验收。
- 分别建立语言能力与参考项目差距的实测报告；对于不可获取的参考权重或数据，明确报告对比限制。
- 依据 B01 预先确定的能力目标，至少有一个合格的 Base Model 可以进入 SFT；不强制要求所有指标超过参考模型。
- 如果某组未达标，记录原因、结果和下一步决策，不用更换评估标准掩盖差距。
- Phase C 依据目标语言及能力选择 Base Model；不默认所有模型都必须进行 SFT，也不默认英文 185M 比中文 104M 更适合所有任务。

**当前下一步：B06.11 / B06.12 本地复验后进入 B07-A；B06.11 已交付；B06.10 专项验证已交付、CPU 专项通过；B06.4 已实现；B06.3 Native DDP + FP32/BF16 AMP 已接入，GPU 性能待验收，B06.5–B06.9 暂缓；完成 B06.11/12 并通过必要本地验收后进入 B07。** B01 能力目标及评估设计见 [B01_model_capability_target.md](B01_model_capability_target.md)。参考权重下载、加载与复评、语料 revision、最终阈值及训练预算的可行性仍待落实；不宣布正式训练完成。


## 最新维护状态（113445 合并交付）

三组正式候选配置及对标目标不变。新增独立 tiny Pilot 配置，仅为工程验证，不作为第四组正式实验。B06 收尾与 B07-A/Cloud Readiness 的实现入口已交付，实际锁定环境与真实语料 Pilot 待执行。详见 [B07 实施手册](B07_local_pilot_and_cloud_readiness.md)。EXP001 Token Budget 保持未定。

## B07-B All-in-One — 当前候选实施（取代此前 B07-B.0–B.6 的独立开发里程碑）

基于 232455：统一 Workflow11 + 验收 YAML + 专项 Test，复用 Workflow01/02/03/04/07；迁移传输用 rsync，保留冻结清单及历史报告原字节。一次性交付，不新增核心训练模块，不要求重复正式数据准备。EXP003 优先有限性能组合，其他模型独立短程验收；实际显存、吞吐、续训、推理和预算/配置均需目标 GPU 实测。详见[当时的训练前验收说明](../History/Training_Readiness_20261127.md)。当前代码为待验收候选，尚未执行持久备份/目标迁移、GPU 验收与人工配置冻结；B08 仍 No-Go。旧阶段记录作为历史证据保留。正式训练预算和 Global Batch 不变；模型架构与数据身份不变。

合并入库记录：Commit `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。代码已入库，不等于 GPU/迁移验收通过。

## Cleanup & Final Hardening（当前候选，待实际验收）

基于 `LLM_From_Scratch_to_Chat_20261127_000358.zip`，只调整 Workflow02/11、验收 YAML、专项测试及维护文档。历史脚本归档，重复日志仅在校验同字节副本后清理；原 Step00–05、正式预算、依赖锁及冻结证据不变。EXP003 最多两个候选延长复测；真实 Pilot 8 步、暂停 4 步，独立测量预热 2 步。当前仍须执行本地回归、独立备份、目标迁移与 GPU 验收，人工冻结后 B08 才 Go。此前分阶段路线及测试记录为历史，不代表本次验收结果。

本地落地（增量，未执行执行包一键清理）：已手工替换 `workflow02_benchmark_precision.py`、`workflow11_final_training_readiness.py`、`final_training_readiness.yaml`、`test_phaseb13_final_training_readiness.py` 为 Cleanup 加强版。未运行 `01_apply_cleanup.py`（无根目录删重/Archive 归档/整份笔记覆盖）；未改 `.gitignore`。保留既有入库记录：Commit `51400d2` / 记录提交 `82ab9f8` / 打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。B08 仍 No-Go。


## 002240 MacBook 单源维护与 Cleanup（本轮实施范围）

MacBook 是唯一源码维护与发布端；Windows/Linux 同步同一 Git commit 或冻结源码 ZIP，独立建立环境。基于 `20261127_002240`，保留已经手工合入的 Workflow02/11、验收 YAML、25 项专项 Test，不重复旧补丁。根目录重复文件仅在原始 Evidence 同字节校验后删除；历史脚本、README、交付报告按 Archive/Verification_Evidence 归档。`.gitignore` 为 Workflow11 冻结 ZIP 设置例外，`.gitattributes` 保护历史证据字节。旧段落保留历史含义。源码更新不等于验收：本地全量回归、独立持久备份、目标迁移、GPU 集中验收、人工配置冻结均需实际执行，B08 仍 No-Go。

## 2026-11-27：Single-Experiment Readiness（最新决策，优先于旧记录）

- 用户报告 MacBook Cleanup/Repair 后 254 passed、0 failed、2 skipped，002240_repaired 发布成功；011502 内容审查与发布清单一致。本补丁尚需重新执行 MacBook 全量验收与发布。
- MacBook 唯一源码维护发布，Linux 云端唯一 GPU 验收训练端；Windows 不再是验收门槛。
- EXP001（104M）采用方案 A 系统级对比，保持自主模型、Tokenizer、Packing、Muon+AdamW、Global Batch 128、Seed 42、原候选预算。仅实测调整计算效率配置。
- 完整备份和迁移 333 项冻结数据。Workflow11 每次显式指定单一 EXP001/002/003，独立搜索、Pilot、Resume、候选配置及报告；取消 EXP003 优先搜索及三组统一放行。
- 先 EXP001 在 2×RTX 4090 48GB 候选环境验收、人工冻结配置、正式训练、质量和产物验收；用户确认通过才启动 EXP002，之后 EXP003。GPU 环境和改装显存稳定性待验证。
- `PASS_PENDING_MANUAL_FREEZE` 只覆盖当前 selected_experiment，非正式授权；`formal_training_authorized=false`。旧三组执行示例及 Windows 验收要求仅为历史。详见[当时的训练前验收说明](../History/Training_Readiness_20261127.md) 与本轮执行手册。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史状态）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

### 三组正式实验状态

| 实验 | 自研模型规模 / 参考 | Tokenizer 与 Dataset | 独立冻结数据备份 | GPU 验收及授权 | 正式训练 / 评估 |
|---|---|---|---|---|---|
| EXP001 | 104.03M / MiniMind2 104M | 已完成 | PASS | PASS / AUTHORIZED_BY_OPERATOR | RUNNING / 待 B09 |
| EXP002 | 约184.83M / sh-lee Nanochat d12 185.60M | 已完成 | PASS | 待独立验收、冻结与授权 | 待执行 |
| EXP003 | 约560.7M / 经典 Nanochat d20 561M | 已完成 | PASS | 待独立验收、冻结与授权 | 待执行 |

当前路线：B07 三组数据准备 → EXP001 GPU 验收 → 独立归档备份 → EXP001 授权 → **EXP001 正式训练（当前）** → EXP001 产物验收及独立保存 → B09 对照评估 → 用户确认 → EXP002 独立验收/训练/评估 → EXP003 独立验收/训练/评估。数据与配置不变时不重复数据准备；三组数据已备份不等于三组模型权重已备份。参考权重实际版本及评估协议仍待 B09 确认。

### 当前验收清单（以最后提供的终端状态为准）

- [x] 三组冻结 Tokenizer / Dataset / 语料准备及 333 项独立归档备份、SHA256 全量回验。
- [x] EXP001 B06.14 原容差 strict_repeat / strict_resume GPU 技术验收（短程）。
- [x] EXP001 正式候选冻结、归档凭证人工接受、正式授权及启动身份检查。
- [x] EXP001 首次训练指标落盘（Step 10，有限 loss、吞吐非零）。
- [ ] Step 500 首次 Validation Loss/PPL；Step 1000 首次 checkpoint；记录真实曲线、两卡利用率、LR、gradient norm、吞吐、显存及异常。
- [ ] EXP001 10705 steps / 701562880 tokens，末步 validation + checkpoint；worker `COMPLETED`、manifest `completed`，最终 `collect` 成功。
- [ ] 最终 checkpoint、Tokenizer、resolved config、manifest、CSV、日志、授权及备份证据独立持久化；检查恢复能力。旧备份仅覆盖冻结数据，不覆盖训练后权重。
- [ ] B09：固定评估文本/任务、参考权重及版本、生成协议、完整评估与系统效率报告；不同 tokenizer 的 token-level PPL 不直接比较；最终质量尚未验收。
- [ ] 用户确认 EXP001 结果后，EXP002 单独进行目标 GPU/配置/严格重复与续训验收、冻结、授权、训练及评估，随后 EXP003。不得继承 EXP001 授权。

## 2026-11-27 — 用户报告 EXP001 预训练完成（最新补充）

B08 训练已完成（用户报告），此前 RUNNING Step10 记录为历史日志；最终 step/metrics/权重、产物收集与独立备份尚待证据，B09 评估与人工确认尚未完成。Phase C/D D++ 仅为代码开发候选，不变更 B06.14 云端冻结 release，也不意味着 EXP002/003 自动授权。

## 2026-11-27 — EXP001 最终产物与下游 SFT 技术验收（当前）

### B08/B09 前置状态（221030 内的归档）

- `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内含 B09_report.md、native_validation.json、final_checkpoint_backup_receipt.json。记录 EXP001 10705 steps、701562880 tokens、最终 Val Loss 2.3211049747467043 / PPL 10.186924383593347；native validation replay 2.321105341911316 / 10.186928123872168；最终权重备份凭证 `EXP001_FINAL_BACKUP_READBACK_PASS`，本次没有访问远端重新回验。
- B09 状态 `B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`；blind_review.csv 仍需人工评审，不能把自动诊断或合成 SFT pilot 当作质量门槛。不同 tokenizer 的 PPL 不直接比较。正式 SFT 仍未授权。
云端 SFT pilot 已使用同一最终 Checkpoint 并校验 SHA256，单卡/双卡技术验收通过；不修改 B08 冻结产物与配置。B09 人工质量审核、C08 正式语料/配置及授权尚待完成；EXP002/003 仍按独立验收推进。详见 [Phase C 验收](../Phase_C_SFT/C01_C07_pre_c08_verification.md)。
