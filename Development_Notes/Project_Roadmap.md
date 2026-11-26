# LLM From Scratch to Chat — Project Roadmap

> 更新日期：2026-11-26
> 文档定位：项目级开发总纲，记录最终目标、Phase A–E 的职责、设计逻辑、阶段之间的因果关系及验收条件。
> 当前源码基准：`LLM_From_Scratch_to_Chat_20261126_162254.zip`（包含依赖同步、验证脚本及云端验收日志；B07-A.1 文档覆盖已确认，本次追加 B07-A.2 记录）。
> 当前进度：Phase A 已冻结；B06 必要模块已实现，B07-A.1 已在 Linux 双卡 FP32 环境验收通过。B07-A.2 真实小语料 CPU/单卡 FP32 Pilot 已验收；当前任务为 B07-A.3.1 Corpus Selection；正式语料、Cloud Readiness、四卡 BF16/性能验收与正式预算冻结仍待完成；未开始正式训练。
> 路线参考：Stanford CS336、MiniMind2、sh-lee/nanochat-d12-base；以独立实现、理解原理和可验证的实验为主，而非追求复刻生产级系统。

## 1. 项目的最终目标

### 1.1 总体目标

从原始文本语料出发，独立设计和实现一套模块化、可训练、可评估、可复现、可进行多轮对话的 decoder-only GPT 系统，完整理解从 Raw Corpus 到 Chat Model 的生命周期。

项目不仅要回答“如何写出一个 GPT”，还要回答：

1. 文本如何转换为模型可以处理的训练数据？
2. Transformer 如何计算下一 Token 的概率，并通过预训练学习语言规律？
3. 如何在有限硬件上训练出具备实际语言能力的 Base Model？
4. 如何将文本续写能力转化为指令遵循与对话能力？
5. 如何把训练完成的模型组织成可使用的对话系统，并客观判断其能力与局限？

### 1.2 最终交付物

- 一套共享、可扩展的核心实现：语料、Tokenizer、Data Pipeline、GPT、训练、推理、SFT 和 Chat Pipeline。
- 可复现的 Base Model 与 Chat Model 训练实验：明确语料、词表、配置、训练预算、版本及 Checkpoint 身份。
- 一个可进行单轮和多轮文本对话的最小 Chat 系统，支持流式输出与基本上下文管理。
- 一套覆盖模块、端到端功能和模型能力的测试与评估体系。
- 完整的开发笔记、实验记录、质量报告和 Git 里程碑。

这里的目标是独立实现、训练和评估可实际运行的小型 Chat Model。Phase B 以 MiniMind2（104M）、sh-lee Nanochat d12（185.60M）与经典 Nanochat d20（561M）为系统级对照，评估自研系统的能力差距，不预设一定达到或超过参考模型，取消经典 d32（1.879B）及更大规模的正式训练计划。

### 1.3 设计原则

- 小白友好：计算过程、数据流和模块边界清晰，优先使用直接、易理解的实现。
- 模块化：核心功能独立，跨阶段复用；避免复制实现或无必要抽象层。
- 渐进式开发：先验证正确性，再扩大训练规模，最后扩展对话能力。
- 保留必要的正确性检查：尤其是数据身份、模型配置、Checkpoint、随机状态及断点续训。
- 实验可复现：固定或明确记录 Seed、数据版本、Tokenizer、配置、代码版本、硬件及结果。
- 以实测驱动优化：显存不足、吞吐瓶颈或能力不足时再做针对性修改，不预先引入复杂框架。

## 2. 为什么划分为 Phase A–E？

一个 LLM 项目存在五种不同层面的问题：工程系统能不能运行、模型有没有学到语言、模型能不能遵循指令、用户能不能与模型交互、能力究竟是否达到目标。它们不能由同一个 PASS 或同一项 Loss 指标代替。

| 阶段 | 核心问题 | 主要产出 | 状态 |
|---|---|---|---|
| Phase A — Base Pipeline Implementation | 如何正确实现 LLM 基础流水线？ | 已验证的 Step00–05、微型 Base Model | 已完成 |
| Phase B — Base Model Scaling | 如何训练具备实际语言能力的模型，并与公开项目对照？ | 三组 Base Model 实验、对比报告及 SFT 候选模型 | B07-A.1 / A.2 已验收；B07-A.3.1 当前 |
| Phase C — Supervised Fine-Tuning | 如何让模型学习指令与对话响应？ | SFT / Instruction-tuned Model | 未开始 |
| Phase D — Chat Pipeline | 如何将训练好的模型变成可交互的对话系统？ | Chat Engine、上下文管理、交互入口 | 未开始 |
| Phase E — Model Evaluation | 如何证明 Chat Model 与系统达到预期目标？ | 综合能力评估、系统验收、迭代建议 | 未开始 |

### 2.1 总体因果关系

```mermaid
flowchart TD
    R[Raw Corpus] --> A[Phase A: Base Pipeline Implementation]
    A --> A1[核心代码 + 功能验收基线]
    A1 --> B[Phase B: Base Model Scaling]
    B --> B1{Base Model 能力达标?}
    B1 -->|否| B2[调整数据、模型或训练预算]
    B2 --> B
    B1 -->|是| C[Phase C: Supervised Fine-Tuning]
    C --> C1{目标指令能力初步达标?}
    C1 -->|否| C2[调整 SFT 数据、模板或训练策略]
    C2 --> C
    C1 -->|是| D[Phase D: Chat Pipeline]
    D --> D1[Chat Engine + 多轮上下文 + 交互入口]
    D1 --> E[Phase E: Model Evaluation]
    E --> F{综合目标达标?}
    F -->|是| G[可使用、可验证的小型 Chat Model]
    F -->|基础语言能力不足| B
    F -->|指令行为不足| C
    F -->|对话组织或推理问题| D
    F -->|核心实现缺陷| A1
```

这是一条主开发路线，而不是绝对单向的瀑布流程。各阶段都有自身验证；Phase E 负责综合验收和问题归因，并可能反馈到前面任何阶段。Phase D 的接口与模板约定可以提前在 Phase C 中制定。

## 3. Phase A — Base Pipeline Implementation

### 3.1 目的：先解决工程正确性

在正式训练模型之前，必须首先确保数据编码正确、模型前向及反向传播正确、训练能够更新参数、保存与恢复状态一致、推理能正确读取训练产物。如果基础流水线存在缺陷，扩大模型只会放大成本，且无法区分是实现错误还是模型能力不足。

因此 Phase A 使用小型人工数据和真实 WikiText-2 子集，以尽量低的计算成本完成完整功能实现及验收，不以生成高质量文本作为本阶段的通过条件。

### 3.2 设计逻辑：Step00–05

| 核心模块 | 为什么需要它 | 输入 | 输出 |
|---|---|---|---|
| Step00 — Corpus | 统一管理原始语料，解除 Tokenizer 和 Data Pipeline 的双向依赖 | 原始数据来源 | 可读取、可划分的文档 |
| Step01 — Tokenizer | 神经网络处理数值而非原始字符串；需要建立编码规则 | Tokenizer 训练语料 | BPE 词表、合并规则及编解码器 |
| Step02 — Data Pipeline | 将编码结果组织为可高效读取的 Next-Token 训练样本 | 文档、Tokenizer、Context Length | Memmap、Index、Dataset、X/Y Batch |
| Step03 — GPT Model | 定义 Token 如何经过 Transformer 计算得到 Logits | Model Config、Token IDs | Logits、可训练的模型参数 |
| Step04 — Training Pipeline | 根据预测误差更新模型权重，并支持评估、保存及恢复 | GPT、训练批次、训练配置 | Base Model Checkpoint、Loss/PPL |
| Step05 — Inference Pipeline | 将训练后的概率预测能力转化为连续文本生成 | Checkpoint、Tokenizer、Prompt | Token 序列、生成文本、Streaming、同 Prompt 多候选生成 |

```mermaid
flowchart TD
    A[Step00: Corpus] --> B[Step01: BPE Training]
    A --> C[Step02: Data Preparation]
    B -->|Tokenizer| C
    B -->|Vocabulary Size| D[Step03: GPT Model]
    C -->|Training Batch X/Y| E[Step04: Pretraining]
    D -->|Initialized Model| E
    E -->|Checkpoint| F[Step05: Inference]
    B -->|Tokenizer| F
    F --> G[Base Model Text Generation]
```

重要设计：独立 Corpus；教学型 BPE 与 tiktoken 编解码；不可变 Dataset 及 SHA-256 身份绑定；RMSNorm、RoPE、GQA、SDPA、MLP；Muon + AdamW、梯度累积、无状态 Scheduler、严格续训；KV Cache、Prefill/Decode、Streaming、同 Prompt 的 Batch Generation。

### 3.3 验收与当前结果

| 验收项 | 实际结果 |
|---|---|
| Step00–05 历史阶段检查 | 595/595 通过 |
| 整体 pytest 回归 | 140/140 通过 |
| CUDA 真实语料 E2E | 12/12 通过，7.10 s |
| CPU 真实语料 E2E | 12/12 通过，18.14 s |
| 产物一致性 | 两次 E2E 各自通过 |
| 严格断点续训 | CPU / CUDA 各自验证通过 |
| 生成质量评估流程 | 已完成，实际模型语言能力仍较弱 |

以上统计口径存在覆盖重合，不应加总为独立测试用例。当前验收模型为 139,584 参数，词表 1,024，Context Length 128，累计训练 204,800 Token 位置，CUDA 验证 Loss 从 6.932615 降至 4.797223，PPL 从 1025.17 降至 121.17。生成仍有明显重复和拼写、语义问题。

版本记录：根据最新项目进度记录，Phase A 的 Git Freeze 已完成，冻结版本 Tag 为 `v0.1.0-base-pipeline`，记录的内容提交为 `b43fa7b`（Tag 所指提交可包含后续冻结记录）。本 Roadmap 不重新读取 Git 引用，也不确认远程推送状态；以本地 Git 和最终验收文档为准。

### 3.4 为什么下一步是 Phase B？

Phase A 证明的是系统能够学习、保存、恢复并生成文本，而不是已经学习到足够的语言知识。当前小模型的语言能力不足，不能仅靠调节 Sampling 解决。下一步应使用已经验收的系统扩大有效训练规模，在合理语料上真正建立语言能力，而非直接进入 SFT。

## 4. Phase B — Base Model Scaling

### 4.1 目的：让正确的系统学到语言

复用 Step00–05，保持自研 GQA、SwiGLU、Weight Tying 等核心架构与推理实现不变；训练流水线按 B06 接入 PyTorch Native DDP，在真实语料上进行三组系统级对照实验。硬件与计算预算用于确定实施可行性，不作为本次选择模型规模的首要依据。

| 实验 | 自研模型规模 | 参考对象 | 预训练语料 | 状态 |
|---|---:|---|---|---|
| EXP000 | 0.14M | 自身工程基线 | WikiText-2 子集 | 已完成 |
| EXP001 | 104.03M | MiniMind2（104M） | MiniMind `pretrain_hq.jsonl` | 待训练 |
| EXP002 | 184.83M | sh-lee Nanochat d12（185.60M） | FineWeb-Edu | 待训练 |
| EXP003 | 560.71M | 经典 Nanochat d20（561M） | FineWeb-Edu（历史分片待锁定） | 待训练 |

三个新模型各自随机初始化，使用各自训练的 BPE（词表目标分别为 6,400 / 65,536 / 65,536）。不增加其他必选模型规模，不复刻 Nanochat 的 MHA、ReLU² 与非共享权重，也不开展额外消融实验。EXP002 采用 FFN 4096 匹配总参数预算，训练目标 3.712B Tokens（可行性待验证）。EXP001 采用 MiniMind2 的 16 层、768 hidden size、8 Q / 2 KV heads 与经典 SwiGLU FFN 2048（8/3 倍），Context Length 512 为候选，实际训练 Token 预算待核实；EXP002 维持 2048 上下文。具体配置、参考版本及待核实事项见 [B00_overview.md](Phase_B_Base_Model_Scaling/B00_overview.md) 与 [B01_model_capability_target.md](Phase_B_Base_Model_Scaling/B01_model_capability_target.md)。

此前 5M/15M/30M、26M/64M、84M/546M 及 MiniMind3 64M 对照等候选路线均由本方案替代。经典 d20 已正式纳入 EXP003，自研候选参数 560,712,960；经典 d32 取消。

EXP003 候选预算 11,219,763,200 Tokens（经典 d20 公开历史记录），T=2048，独立 BPE 65536；正式配置、参考 Base 权重身份和成本待核实。正式训练候选为单节点 4 × RTX PRO 6000 Blackwell 96GB 或 4 × H100 80GB，DP=4、PP=TP=1；正式候选 BF16 AMP，保留 FP32 对照与 Muon + AdamW。高级并行技术暂缓，不为每个后端重新全量训练；仅在 Pilot 证实瓶颈后另行评估。详见 [B06 并行训练路线](Phase_B_Base_Model_Scaling/B06_training_configuration.md)。

### 4.2 设计逻辑与实施步骤

| 编号 | 任务 | 为什么在此时做 | 主要产出 |
|---|---|---|---|
| B.1 | Model Capability Target | 已选参考规模后，明确目标语言、参考模型与评估口径 | 能力边界、Benchmark 协议 |
| B.2 | Hardware & Compute Budget | 显存、吞吐及可接受训练时间限定可行实验 | 资源预算及候选配置范围 |
| B.3 | Corpus Selection | 模型学习的知识和语言模式来自训练数据 | 语料选择、Train/Val/Calibration/Test 划分与版本 |
| B.4 | Tokenizer Design | 词表改变编码效率、序列长度、Embedding 参数和输出空间 | 词表及 Tokenizer 训练方案 |
| B.5 | Model Scaling | 落实三组已选架构配置，核对冻结源码及实际词表 | 三份 Model Config、精确参数量 |
| B.6 | Distributed Training Architecture & Configuration | 参数初始化后需要充分且稳定的有效训练 | Native DDP、分布式保存与恢复、优化器正确性、监控与验证；FP32/BF16 AMP、Batch、LR、Token Budget；高级并行暂缓 |
| B.7 | Pilot Training | 功能正确性与真实规模资源可行性需分别验证 | B07-A.1 环境及回归、B07-A.2 真实小语料 Pilot、B07-A.3 正式语料准备、Cloud Readiness、B07-B 正式云端验收 |
| B.8 | Base Model Pretraining | 用确认的配置进行正式预训练 | 独立运行目录、Checkpoint、指标 |
| B.9 | Base Model Quality Evaluation | Loss 降低并不必然意味着生成质量达标 | 定量与定性评估、能力结论 |

```mermaid
flowchart TD
    A[三组 Benchmark 能力目标] --> B[硬件与计算预算]
    A --> C[选择训练语料]
    C --> D[Tokenizer 设计]
    D --> E[Dataset 与 Context Length]
    B --> F[落实 104M / 185M / 561M 候选模型配置]
    D --> F
    E --> G[训练配置与 Token Budget]
    F --> G
    G --> H[Pilot Training]
    H --> I{显存、吞吐、稳定性可接受?}
    I -->|否| J[分析资源瓶颈、调整 Batch 或训练配置]
    J --> G
    I -->|是| K[正式预训练]
    K --> L[Base Model Quality Evaluation]
    L --> M{语言能力达到目标?}
    M -->|否| N[分析数据、训练预算与能力差距]
    N --> C
    M -->|是| O[选定 Base Model 进入 SFT]
```

### 4.2.1 本地与云端实施分工

本地负责设计、源码维护、配置与版本管理；B07-A 是功能验收阶段，不限定物理执行位置。Windows torchrun/libuv 受阻后，已使用 Ubuntu 22.04.5、2 × RTX 2080 Ti（每卡可见 21.66 GiB）完成 B07-A.1 Linux 双卡 FP32 验收。B07-A.2 已使用该服务器完成真实 WikiText-2 的 CPU 单设备和单卡 FP32 Pilot（4 steps、512 tokens/次），下载/审计/暂停恢复/推理及数据指纹核对通过。B07-A.3.1 先确认正式语料来源与版本。完整语料下载、扫描、划分、正式 BPE 与 Dataset Preparation 在合适的云端资源上进行；再做 Cloud Readiness 与 B07-B 正式四卡容量、吞吐、稳定性和 B01 阈值校准，冻结配置后执行 B08/B09。数据处理优先 CPU/RAM/磁盘资源；当前双卡通过不替代正式四卡 BF16 验收。

### 4.3 实验设计原则

- 保持已验收核心架构不变，调整实验配置与 Workflow，并适配原生分布式框架；不重写核心架构。若真实规模暴露实现问题，单独提出改进方案并经回归验收。
- 本次三组正式实验各自训练独立 Tokenizer 并准备独立 Dataset；不同 Context Length 或其他影响索引的数据配置须重新准备相应版本。
- 独立训练不同规模模型时可以重新初始化，不默认继承较小模型权重。
- 三组实验分别对标各自参考模型，而非三组之间的严格 Scaling 实验。记录 Token 预算、原始文本字节量、FLOPs 及数据分布；不将系统级差距归因于单个组件。
- Loss/PPL 只在相同 Tokenizer 与可比评估数据上直接比较；跨词表采用相同原始文本及评分口径的 BPB，并比较固定 Prompt 的生成质量。Nanochat 组优先对齐 CORE 评估协议。
- 若继续原训练任务，严格 Resume Training 应恢复原有训练状态；若启动新的训练阶段，则应记录继承权重、新数据、优化器和调度等策略，不将两者混同。

### 4.4 阶段验收条件（Base Model Quality Gate）

1. 训练稳定、Checkpoint 可恢复、身份一致且实验可追溯。
2. 在固定验证集上 Next-Token 预测能力改善，评估未出现明显异常。
3. 在未用于训练的目标领域 Prompt 上，生成具有基本语法、语义相关性和短程连贯性，明显减少无意义重复。
4. 预先定义评估样本、采样协议和判定规则；Pilot 后确定合理的定量阈值，不从原 WikiText-2 PPL 直接套用阈值。
5. 三组实验分别形成参考模型对照报告；参考权重缺失或评估集无法对齐时，明确结论限制。
6. 至少一个 Base Model 的能力范围与下一阶段 SFT 目标匹配；不预设必须超过参考模型。

### 4.5 为什么下一步是 Phase C？

Base Model 的主要训练目标是预测下一 Token，因此它自然具备文本续写能力，但不会必然理解 User/Assistant 角色，也不保证按要求回答问题。需要专门的指令数据和监督信号，将已有语言能力转化为更可控的响应行为。

## 5. Phase C — Supervised Fine-Tuning（SFT）

### 5.1 目的：从文本续写转向指令遵循

使用 Phase B 选定的 Base Model 作为初始化，利用结构化指令和对话数据进行监督微调，得到 Instruction-tuned / SFT Model。

示意：Base Model 对 `Explain why plants need water.` 可能继续生成相关文本；SFT 的目标是让模型以回答用户请求的形式直接输出解释。这个例子仅说明训练目标变化，并非当前模型实际输出。

### 5.2 为什么 SFT 不等同于重新预训练？

Pretraining 从大量普通文本学习语言统计规律与知识；SFT 通常继承已有模型权重，利用明确的输入—目标响应样本强化指定行为。二者仍可使用自回归 Cross-Entropy，但训练样本组织和监督位置不同。SFT 不能保证弥补基础模型严重缺失的语言能力，也不能自动保证真实性、安全性或通用推理能力。

### 5.3 设计逻辑

| 任务 | 前因 | 设计产出 |
|---|---|---|
| 明确 SFT 能力范围 | 基础模型决定可行任务边界 | 指令任务定义、目标回答风格 |
| 选择及整理 SFT 数据 | 监督信号来自示范响应 | 指令、输入、回答及多轮样本；独立评估集 |
| 设计 Chat Template | 角色和轮次需要稳定的序列表示 | User / Assistant / 可选 System 格式与终止标记 |
| 构建 SFT Dataset | 需要将对话结构变为模型训练序列 | Input IDs、Labels、Loss Mask 等 |
| 继承 Base Model 权重 | 利用已学到的语言规律 | 可训练的 SFT 初始化模型 |
| 执行 SFT Training | 通过目标回答监督调整参数 | SFT Checkpoint、训练和验证指标 |
| 初步行为评估 | 确认训练是否真的改变了指令行为 | Base vs SFT 对比、候选 Chat 权重 |

```mermaid
flowchart TD
    A[Phase B: Base Model Checkpoint] --> E[SFT Training]
    B[Instruction / Conversation Data] --> C[Chat Template + Tokenizer]
    C --> D[Token IDs + Labels + Loss Mask]
    D --> E
    E --> F[SFT Checkpoint]
    F --> G[Instruction-following Evaluation]
    G --> H{目标指令行为初步达标?}
    H -->|否| I[分析数据、模板、训练策略或基础能力]
    I --> E
    H -->|是| J[Phase D: Chat Pipeline]
```

建议优先复用 Step01、Step03、Step04 的通用能力，必要时新增 `Step06_sft/` 负责对话数据、监督 Mask、SFT 训练组织等专属逻辑。Chat Template 必须与后续推理一致；若现有 Tokenizer 缺少必要角色或终止标记，应制定兼容方案，不能直接替换词表而继续沿用原模型权重。初期可采用 Assistant 响应位置计算 Loss 的明确方案，具体 Mask 策略需经实验验证。

### 5.4 阶段验收条件

- SFT 数据格式、角色边界、终止标记和 Labels/Mask 正确；不存在训练与评估样本泄漏。
- 预训练权重正确加载，训练可完成、保存并恢复，模型产物具有清晰版本身份。
- 与 Base Model 在同协议下比较，目标范围内指令遵循、回答相关性或格式遵循有所改善。
- 不仅观察 SFT Loss，还检查实际输出与基础语言能力是否出现明显退化。
- 固定 Chat Template、Tokenizer 和终止规则，形成 Phase D 可调用的模型产物及接口约定。

### 5.5 为什么下一步是 Phase D？

SFT 得到的是具有目标响应行为的模型权重。权重不会自动管理历史消息、构建下一轮 Prompt、处理上下文窗口或提供用户界面。需要将训练约定落实为可重复调用的 Chat 系统。

## 6. Phase D — Chat Pipeline

### 6.1 目的：从模型权重到可交互系统

将 Phase C 的模型、Tokenizer 和 Chat Template 连接至既有推理引擎，实现单轮及多轮交互、流式响应、上下文控制和会话管理，形成可使用的最小 Chat 系统。

### 6.2 设计逻辑

| 模块 | 为什么需要 | 职责 |
|---|---|---|
| Model Loading | 模型、词表和配置必须匹配 | 加载 SFT Checkpoint，并验证身份 |
| Conversation History | Transformer 需要显式输入历史上下文 | 管理 User/Assistant 消息列表 |
| Chat Template | 训练与推理序列格式必须一致 | 将消息组织为模型可理解的 Prompt |
| Context Management | 模型存在最大 Context Length | 管理输入、输出预算与历史裁剪，保持角色边界 |
| Generation Engine | Chat 仍是自回归生成任务 | 复用 Step05 的 Sampling、KV Cache、Streaming |
| Response Processing | 模型输出包含 Token 和可能的终止标记 | 解码、处理结束条件、返回响应文本 |
| Chat Engine / CLI | 用户需要明确的交互入口 | 组织单轮、多轮和会话重置等行为 |

```mermaid
flowchart TD
    A[用户输入] --> B[Conversation History]
    B --> C[Context Management]
    C --> D[与 SFT 一致的 Chat Template]
    D --> E[Tokenizer Encoding]
    E --> F[Step05 Inference Engine]
    G[SFT Checkpoint + Model Config] --> F
    F --> H[Prefill / Decode / Sampling]
    H --> I[Stop Condition + UTF-8 Decoding]
    I --> J[Assistant Response / Streaming]
    J --> K[将完成的响应写入历史]
    K --> B
```

建议新增 `Step07_chat_pipeline/` 来承载 Chat 专属逻辑，复用 Step05 的通用生成能力，不重复实现 Model Forward 或 Sampling。Phase C 设计的 Template 应有单一可信定义供训练和推理复用，具体放置位置在实施时确定。

当前 Step05 的 Batch Generation 支持同一 Prompt 的多个候选结果，并不等同于独立多用户请求并发。多请求服务、Continuous Batching、Web API 和生产部署均不是本阶段的必要条件；可在最小 Chat 系统验收后单独扩展。

### 6.3 阶段验收条件

- SFT Checkpoint 与 Tokenizer 能正确加载，训练/推理 Chat Template 一致。
- 单轮问答、多轮历史组织、终止规则、会话重置及 Context Length 边界行为正确。
- Streaming 拼接结果与对应非流式生成一致（相同模型、输入及确定性采样条件）。
- 用户中断生成后的资源和会话状态处理明确，不污染下一轮交互。
- 具有一个可实际操作的最小 CLI 或等效交互入口；可重复运行测试。

### 6.4 为什么下一步是 Phase E？

能够打开对话框并生成回答，只说明交互流程可运行，不代表模型理解了指令、回答事实正确、能保持多轮一致性或具有足够性能。需要在独立评估协议下验证整个 Chat 系统。

## 7. Phase E — Model Evaluation

### 7.1 目的：证明能力边界并完成综合验收

对 Phase B 的 Base Model、Phase C 的 SFT Model 及 Phase D 的 Chat 系统开展统一、可追溯的评估。重点区分模型能力、采样策略、对话组织和系统性能，避免仅凭几个优秀输出或低 Loss 判断成功。

Phase B 和 Phase C 已经有阶段性评估；Phase E 不替代它们，而是在模型与交互系统整合后进行最终综合评估。

### 7.2 评估维度

| 维度 | 主要问题 | 建议指标或方法 |
|---|---|---|
| Base Language Ability | 语言是否通顺、是否具备基本续写能力 | 同文本 BPB、可比 Loss/PPL、未见 Prompt、CORE 等匹配任务 |
| Instruction Following | 是否完成明确要求、遵守格式或长度约束 | 固定指令任务、任务通过率、规则校验 |
| Conversation Quality | 是否理解历史消息、保持人物和话题一致 | 单轮/多轮评估集、上下文依赖任务 |
| Reliability & Limitations | 是否存在明显编造、无关回答、异常重复或越界行为 | 目标领域事实检查、不确定性样例及边界测试 |
| Inference Performance | 是否可以在目标硬件上稳定交互 | TTFT、Decode Tokens/s、峰值显存、延迟 |
| Engineering Correctness | 系统是否因功能升级而回归 | 完整 pytest、CPU/CUDA E2E、产物身份检查 |
| Reproducibility | 评估结果能否重新获得 | 固定模型身份、评估集、协议、Seed、硬件及代码版本 |

具体测试任务、通过阈值和评估集规模在能力目标明确后确定；评估应保留独立样本，不使用最终测试集反复调参。需要区分人工判断与自动指标，单一指标不能充分证明语言质量。

### 7.3 因果诊断与反馈闭环

```mermaid
flowchart TD
    A[Base Model + SFT Model + Chat System] --> B[固定评估集与评估协议]
    B --> C[定量指标 + 生成质量 + 系统测试]
    C --> D{是否达到目标?}
    D -->|是| E[最终验收报告 + 版本冻结]
    D -->|否| F{主要问题归因}
    F -->|语言能力不足| G[Phase B: 数据、模型、训练预算]
    F -->|指令响应不足| H[Phase C: SFT 数据与监督方式]
    F -->|多轮上下文或格式错误| I[Phase D: Template、History、Context]
    F -->|数值或功能错误| J[核心模块修复 + 回归测试]
    F -->|采样导致重复或不稳定| K[对照实验调整推理配置]
    G --> B
    H --> B
    I --> B
    J --> B
    K --> B
```

具体问题可能同时存在多个原因。应通过对照实验定位，例如固定 Checkpoint 比较 Sampling，固定 Template 比较 Base/SFT，或直接核对模型 Forward 与缓存路径，而不是只根据表象归因。

### 7.4 最终验收条件

- Phase A–D 的必要功能及新增功能通过回归与端到端验证。
- Base Model 和 SFT Model 具有明确的能力边界和对照实验记录。
- Chat 系统在目标任务、硬件资源及预先定义的质量要求内达到可接受表现。
- 交付可复现的训练配置、模型身份、评估报告、使用说明及版本里程碑。
- 明确尚未解决的能力和工程限制，不将领域型小模型宣称为通用助手。

Phase E 结束后，项目的 From Scratch to Chat 主目标即完成。原规划中的 Phase F — Deployment 可作为可选后续扩展，涉及 Web UI、API、多请求服务或生产化部署；不将它混入本次要求的 A–E 主线。

## 8. 核心代码、实验与阶段记录的关系

Phase 表示项目开发生命周期；Step 表示共享的功能模块。Phase A 首次开发 Step00–05，不意味着这些代码只供 Phase A 使用。Phase B 复用它们进行正式训练，Phase C/D 在其基础上增加专属功能。

| 阶段 | 核心代码的演进 |
|---|---|
| Phase A | 完成 Step00–05 并冻结经过验收的基线 |
| Phase B | 复用 Step00–05；三组实验配置、训练及评估 Workflow；必要改进另行验收 |
| Phase C | 复用基础训练能力，计划新增 Step06_sft |
| Phase D | 复用 GPT、Tokenizer、Inference，计划新增 Step07_chat_pipeline |
| Phase E | 复用各阶段评估能力，必要时新增综合评估 Workflow；不预设必须新增 Step08 |

以下为建议的目标目录结构，不表示当前已经完成目录迁移或创建全部文件：

```text
LLM_From_Scratch_to_Chat/
├── Step00_corpus/
├── Step01_tokenizer/
├── Step02_data/
├── Step03_model/
├── Step04_training_pipeline/
├── Step05_inference_pipeline/
├── Step06_sft/                         # 未来
├── Step07_chat_pipeline/               # 未来
├── Experiment_Settings/
│   ├── config_loader/
│   │   └── config_loader.py
│   └── pretraining_configures/        # YAML 正式实验候选配置
│       ├── exp001_minimind_104m.yaml
│       ├── exp002_nanochat_185m.yaml
│       └── exp003_nanochat_d20_561m.yaml
├── Workflows/
│   ├── Phase_A_Base_Pipeline/         # 原阶段性验证与 E2E
│   └── Phase_B_Base_Model_Scaling/    # 正式模型训练任务
├── Test/
│   ├── test_phase_A/                 # 原有功能回归
│   └── test_phase_B/                 # Phase B 专项测试
├── Development_Notes/
│   ├── Project_Roadmap.md
│   ├── Phase_A_Base_Pipeline/         # 原有七份验收与开发文档
│   └── Phase_B_Base_Model_Scaling/
│       ├── B00_overview.md
│       ├── B01_model_capability_target.md
│       ├── ...
│       └── Experiments/
│           ├── EXP000_verification_baseline.md
│           ├── EXP001_minimind_104m.md
│           ├── EXP002_nanochat_185m.md
│           └── EXP003_nanochat_d20_561m.md
├── datasets/                          # 原始语料与缓存
├── outputs/                           # 独立的验证与实验产物
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
└── .gitignore
```

- `Experiment_Settings` 定义本次实验使用什么参数，核心模块内部 Config 类定义参数规则。
- `Workflows` 负责如何执行实验或验证任务，不重复实现核心算法。
- `Test` 按 Phase 组织，Phase A 功能测试只迁移、不复制；从 `Test/` 执行可覆盖所有阶段。
- `Development_Notes` 负责为什么这样设计、每阶段如何推进、实验结果与后续决策。
- `outputs` 隔离验收与正式训练产物；同名实验的不同 Run 使用独立版本，保存配置和身份信息。

如果调整 Phase A Workflow 的目录层级，需要核对模块导入、`Path(__file__).parents`、README 和文档命令路径，重新运行必要回归与 E2E；不能把原目录结构的验收直接视为迁移后验收。保留原 Git Tag，不覆盖既有冻结基线。

## 9. 当前进度与下一步

| 里程碑 | 状态 | 说明 |
|---|---|---|
| Phase A — 核心实现及验收 | 完成 | Step00–05，历史 595/595，回归 140/140，双设备 E2E 各 12/12 |
| Phase A — Git Freeze | 已完成（最新进度记录） | `v0.1.0-base-pipeline`；本文件不重新核验 Git 引用 |
| Phase A 目录重组后复验 | 已完成 | 用户运行日志：Readiness 61/61、Regression 140/140、Strict Resume 18/18、CUDA v003 与 CPU v004 E2E 各 12/12；累计 243 项检查，非独立用例 |
| Phase 目录重组 / Roadmap / B00 入库 | 已完成 | Commit `0a5bb9d`；保留原 Tag，不覆盖冻结基线 |
| Phase B — B00 总体设计 | 路线已确定 | MiniMind2、sh-lee Nanochat d12、经典 d20 三组系统级对照；B00_overview.md |
| Phase B — B.1 能力目标 | 设计已整理 | 能力边界与评估协议见 B01；权重下载复评及具体阈值待落实 |
| Phase B — B02–B04 | 设计完成 | 完整语料、Tokenizer、Dataset 与资源实测留到云端 |
| Phase B — B05 | 候选配置回归通过 | Commit `1e1bd92`；最新 Linux 全量回归通过；正式词表待核对 |
| Phase B — B06.1–B06.4 + 结构整理 | Linux 双卡 FP32 范围通过 | 历史 Commit `8f66e38`；DeviceMesh、Native DDP、bucket view、resume 专项通过；原生 BF16 与四卡待验 |
| Phase B — B06.10 | Linux 双卡 FP32 专项通过 | 历史 Commit `ba1c0d8`；Distributed optimizer semantics verification passed；四卡/BF16 待验 |
| Phase B — B06.11 | Linux 回归通过 | CSV、固定范围验证、续训日志已回归；真实 WandB 服务及正式规模监控待验 |
| Phase B — B06.12 / B06.13 | Linux 回归通过 | Experiment Runner、收尾修复、Local Pilot 集成测试 16/16；NCCL 故障传播待验 |
| Phase B — B07 数据优化 | 已合并，回归通过 | HF SDK 已锁定，向量化专项纳入回归；WikiText-2 真实下载及离线路径复用已通过；正式规模 IO 待验 |
| Phase B — B07-A.1 | 已验收（Linux 双卡 FP32） | 环境 24 PASS/0 FAIL/3 SKIP；完整脚本 29 PASS/0 FAIL/2 SKIP；全量 pytest 212 passed/2 skipped |
| Phase B — B07-A.2 | 已验收（真实小语料 CPU/单卡 FP32） | 91,968 参数，280 vocab，Step 2 暂停/Step 4 完成；来源、Tokenizer、Dataset 指纹一致，HF 离线复用通过 |
| Phase B — B07-A.3.1 | 当前任务 | Corpus Selection：核对 B03 三组语料、版本、许可、分片与预算边界；尚未下载正式语料 |
| Phase B — Cloud Readiness / Git Freeze | 待执行 | 正式语料、预算与配置预检；最终 Git commit 尚未确认 |
| Phase B — B07-B / B08 / B09 | 待实施 | 云端 Pilot、正式配置冻结、训练及评估 |
| Phase C / D / E | 未开始 | 依赖前置阶段的实际能力与验收结果 |

近期行动顺序：

1. [x] 将本 Roadmap 放入 `Development_Notes/Project_Roadmap.md`（Commit `0a5bb9d`）。
2. [x] 按已讨论方案规划文档与 Workflow 归档；保留 Step00–05，迁移后完成必要验证。
3. [x] 将已整理的 `B00_overview.md` 放入 Phase B 文档目录，确立三组实验路线。
4. [x] 整理 `B01_model_capability_target.md`，确定新参考对象、目标语言、能力边界及评估设计；具体版本与阈值仍待核验。
5. [x] 整理 B02–B04 设计；建立 B05 YAML 候选配置，不在本地准备完整语料（Commit `1e1bd92`）。
6. [x] 完成 B06.3 Native DDP + FP32/BF16 AMP、B06.4 分布式 Checkpoint，以及 092134 结构整理（Commit `8f66e38`）。下一步 B06.10 → B06.11 → B06.12；B06.5–B06.9 保留编号但暂缓。
7. [x] B06.10 专项验证实现与交付（基准 `094344.zip`，CPU 专项通过，用户 Windows 本地回归通过，云端待验收）。
8. [x] 合并入库 B06.10–B07-A（监控、Experiment Runner、Local Pilot / Cloud Readiness；Commit `ba1c0d8`，源码包 `132413.zip`）。
9. [x] B07 数据下载与 Dataset 向量化已合并；依赖同步至 `162254.zip`。
10. [x] B07-A.1 Linux 双卡 FP32 环境与功能回归（2026-11-26，证据见 [完整云端日志](../cloud_full_verification.txt)）。
11. [x] B07-A.2：真实小语料 CPU/单卡 FP32 Pilot 已通过（2026-11-26，见 Development Log）；脚本及日志建议归档。
12. [ ] B07-A.3.1 正式 Corpus Selection → 分批下载、划分、审计、BPE、Dataset；Cloud Readiness 与 Git Freeze；在正式四卡环境完成 B07-B，再冻结配置并执行 B08/B09。

## 10. Roadmap 维护原则

本文件是总纲而非流水账。只在阶段完成、关键技术路线调整、重要实验结论或 Git 版本里程碑发生时更新；具体代码、测试日志和训练参数记录在对应 Step、Phase 或 Experiment 文档中。

最终主线始终保持清晰：

**Phase A 建立正确的系统 → Phase B 建立语言能力 → Phase C 建立指令响应能力 → Phase D 建立对话交互能力 → Phase E 验证能力与系统边界。**


## 2026-11-26 — 当前实施路线（覆盖历史“下一步”描述）

B06 Final Hardening（已实现）→ B07-A.1 Linux 双卡 FP32 环境与功能验收（已通过）→ B07-A.2 真实小语料端到端 Pilot（已通过） → **B07-A.3.1 Corpus Selection（当前）** → 正式数据准备 / Cloud Readiness / Git Freeze → B07-B 四卡容量、正确性、性能与真实数据验证 → B08 正式训练 → B09 统一评分、BPB 和标准 Benchmark → Phase C SFT → Phase D Chat → Phase E 综合评价。

验收边界：双卡 FP32 不代表原生 BF16、四卡、正式规模吞吐、正式大语料下载、真实 WandB 或 NCCL 故障传播已经通过。Windows launcher 兼容性未修复；Linux 替代验收已通过。本轮只更新文档，不修改训练算法、实验 YAML 或重新运行测试。参考 [B06 收尾](Phase_B_Base_Model_Scaling/B06_Training_System/B06_13_final_hardening.md) 和 [B07 手册](Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。


B07-A.2 证据：`real_corpus_local_pilot.log`，实验 `b07a2_20261126T083337Z_wOshCw`；原始语料固定 revision，CPU/GPU 训练均完成，HF 离线复用通过。完整实测数值及哈希见 [Development Log](Development_Log.md)。正式候选来源见 [B03](Phase_B_Base_Model_Scaling/B03_corpus_selection.md)；当前未冻结正式语料。
