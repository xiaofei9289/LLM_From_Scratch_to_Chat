# C00 — SFT 总体架构（D++ 独立任务流水线 + 公共基础设施）

本页介绍 SFT 数据准备、训练和评估。Base、Mid 和 SFT 的阶段衔接见 [后训练总览](../Phase_C_Post_Training/C00_overview.md)。

## 2026-11-30 — Stage06 Minimal Refactor A–H

当前开发版本继续采用 D++ 独立 SFT 任务流水线与公共训练基础设施。

保留 Step06_post_training 七文件架构：

- post01_conversation: Conversation Protocol。
- post02_chat_template: Token IDs 与 Assistant Mask。
- post03_sft_data: 离线数据编码、身份验证及发布。
- post04_sft_dataset: Conversation 样本、Padding 与 Labels。
- post05_sft_trainer: Assistant-only Global Token Mean。
- post06_sft_train: 训练入口、父权重继承与 DDP Runtime。
- post07_sft_evaluate: Assistant Loss / PPL。

继续复用 tiktoken、Stage02 IndexedTokenCorpus、
Cyclic Batch Sampler、Stage03 GPT 和 Stage04 BaseTrainer。

不合并 GPTDataset 与 SFTDataset，不改变 SFT 数学，
不引入 TRL、Accelerate 或新的依赖。

本地专项测试 74/74 PASS，全阶段回归 623 passed，
跨版本数据比较 20/20 PASS、训练比较 8/8 EXACT PASS。

该记录仅更新当前开发版本，不替代下方历史 EXP001 正式运行身份。

---


## 当前权威状态（2026-11-28 · EXP001 v3 技术验收完成）

> 本节优先于下方全部历史状态、旧待办及候选验收门槛；历史内容原样保留。技术验收已完成，归档结项尚待独立备份及冻结核对。不得将本次 PASS 理解为模型质量达标、生产就绪或其他实验的训练授权。

- 正式验收源码：`0e099e4e1d26c76e081a9756b09f773dc997fbb9`，源码发布 ZIP SHA256 `ed7a6ebadf8e12d48164b0f186070569c7394f1ba083cbe08bce36a444c3528b`。后续纯文档提交不替代此正式运行身份。
- 原始验收包：`EXP001_Final_Acceptance_v3_20261128T091956_145633Z.tar.gz`，SHA256 `f32fdd42078a9bf8549fa76dd84e6230cbc3c63167bbab85dacd8186d6fbae28`；MacBook 下载校验 PASS，内部75/75文件校验、29/29阶段 PASS、12/12条件完整。完成时间 2026-11-28 09:48:09 UTC（UTC+8 17:48:09）。
- `EXP001_E_F_TECHNICAL_COMPLETE`；Phase E `E_AUTOMATED_EVALUATION_COMPLETE`；Phase F `F_GPU_SMOKE_AND_HTTP_MEASURED_ALL_REQUESTS_SUCCESS`。未重新训练，临时服务已停止。
- C08 历史训练源码身份 `UNRECOVERED`，仅 EXP001 已记录有限评估例外，不修改历史身份，不继承到 EXP002/003。E07 需要另一组正式实验；真实模型浏览器 DOM、生产长稳及 GPU kernel 同时性未验收。

EXP001 C08 已完成18262/18262 steps，C09.02 Assistant NLL 1.9959423281987552 / PPL 7.359134481466114；C09/D06 v2 自动评估完成，严格通过率1/100不是语义正确率。不同监督范围的 PPL 不直接比较。

---

## 历史记录（以下保留原文，不作为当前执行清单）


> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 最新：** C08 18262/18262 已完成，C09.02 正式 FP32 Assistant NLL `1.9959423281987552` / PPL `7.359134481466114` 已归档（见 [C09](C09_sft_evaluation.md)）。本地 Phase C 含于139/139联合回归；正式生成与人工审核仍待执行，夸克增量最终回验及历史源码归档待确认。不重跑 C08 或正式定量评估。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，合并入库 Commit `14ac456`（`14ac4568e96a7cd2f68ad0fa6f0598fd4b874010`）；对应打包 `LLM_From_Scratch_to_Chat_20261128_111133.zip`。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

> **当前执行方案（2026-11-27）：** C01–C07 短程技术验收通过，用户已更新本地笔记；C08 改为单组 EXP001-SFT 精简路线（正式数据准备 → 配置生成/人工确认 → 正式训练首20步检查后继续）。准备工具已交付但未在云端实测；正式数据、实际预算、B09 人工审核及 C08 授权仍待完成。无独立性能 Pilot、无额外对照实验，不修改核心算法或冻结 B0614。

**当前基准与状态：** `LLM_From_Scratch_to_Chat_20261127_221030.zip` + 一键验收适配包；EXP001 B08 完成，B09 自动评估与最终备份回验已有归档。C01–C07 技术验收通过，D++ 核心建议阶段性冻结；B09 人工质量审核与 C08 授权仍待完成。历史 B0614 release 保持不变。

## 1. 目标与分工

将已训练 Base Model 的文本续写能力转化为指令遵循及多轮对话能力。继续使用 Step01 冻结 BPE、Step03 GPT、Step04 公共工具和 Step05 Token Generator。新增 Step06（SFT）与 Step07（Chat）。

```mermaid
flowchart TD
    A[JSONL messages train/val] --> B[Conversation normalization]
    B --> C[Shared token-level chat template]
    T[Frozen BPE] --> C
    C --> D[Token IDs + uint8 mask]
    D --> E[Immutable memmap + manifest]
    E --> F[SFT Dataset: shift / right padding / ignore index]
    F --> G[Cyclic sampler + DataLoader]
    H[Base Model Checkpoint] --> I[Load weights only / new AdamW]
    G --> J[Independent SFT Trainer]
    I --> J
    K[Common loss / scheduler / checkpoint / runtime] --> J
    J --> L[SFT Checkpoint]
    L --> M[Assistant NLL / PPL]
    L --> N[Independent Chat Engine]
    C --> N
    N --> O[Shared Step05 Generator / KV cache / sampling / streaming]
    O --> P[Assistant message]
```

## 2. 四项设计决策

| 问题 | 原 D+ | D++ 决策与原因 |
|---|---|---|
| Training Loop | 修改既有 Trainer | 独立 SFTTrainer；预训练 Trainer/入口字节不变；避免在 Phase A/B 已验收代码中增加任务条件分支 |
| Loss 归一化 | Global Token Mean | 保留，SFT 的有效标签数随回答长度变化；在独立 Loop 内实现 |
| Checkpoint | 原系统扩展 | 现有 `pipeline05_checkpoint.py` 为公共工具，兼容原路径；新 task_identity 与只继承模型权重的接口；不重新写保存序列化 |
| Chat Generation | 调用底层生成接口 | Step07 独立 ChatEngine/CLI/固定 prompts 评估；复用 Step05 单一自回归生成循环；训练/推理共享模板 |

**不需要新的 BaseTrainer/AbstractTrainer。** 公共工具物理位置暂不迁移；仅 4 个已存在 Python 公共文件增加向后兼容接口（loss、optimizer、checkpoint、inference loader）。既有 scheduler、evaluator、data loader、monitor、DDP runtime 均复用。Step06 的核心及数值评估不依赖 Step07；Step07 单向依赖 Step06 对话协议。Phase C 核心代码已通过本次 CPU 与真实 GPU 短程验收；正式训练须等 B09 人工审核通过并确认 SFT 数据和预算。

## 3. 文件职责

| 文件 | 主要责任 |
|---|---|
| post01_conversation.py | 校验 user/assistant 交替；首个 system 合并进 user |
| post02_chat_template.py | 模板版本；普通文本与特殊 Token 隔离；同步 mask；generation prompt |
| post03_sft_data.py | JSONL 离线编码、过滤、去重、memmap、数据身份 |
| post04_sft_dataset.py | 单对话取样，shift、右 padding、masked labels |
| post05_sft_trainer.py | 独立 train_step/train、全局梯度归一化、公共 checkpoint/monitor/evaluator |
| post06_sft_train.py | 继承 Base 权重、创建新 AdamW、DDP 初始化、resume、CLI |
| post07_sft_evaluate.py | 完整验证集 Assistant Loss/PPL，FP32 定量报告 |
| chat01_engine.py | 消息到 token prompt，停止标记，调用 Step05，UTF-8 streaming |
| chat02_cli.py | 历史消息管理、交互、reset/quit |
| chat03_evaluate.py | 固定 prompts 生成报告，供人工判定能力 |

## 4. 初期范围与延期

只支持全参数 SFT、文本 messages、固定长度右 padding、无 packing、Native DDP/FP32 或 BF16 AMP。FP32 主权重及梯度通信，单节点共享文件系统；不使用 GradScaler。可选 compile/native GQA 等由已有 TrainingConfig 控制，目标 GPU 短程验收已通过；具体 compile 等开关以实际 pilot.yaml 为准，正式性能配置仍待确认。SFT 不预先引入 DPO/GRPO、LoRA、工具调用、API/Web、自动历史截断、复杂 packing。禁止将 pilot 配置称为正式训练配置。

详见 [C01–C07 实现笔记](C01_C07_sft_implementation.md) 与 [D00](../Phase_D_Chat_Pipeline/D00_chat_engine.md)。

## 5. C08 前验收结论（历史）

### 当时 C08 Go / No-Go 清单（历史）

- [x] D++ 合并、锁定环境、真实 tokenizer、CPU 专项/回归与 Tiny Overfit（macOS/Linux）。
- [x] EXP001 parent 身份校验、单 GPU FP32、双 GPU BF16 短程 DDP、Repeat/Resume 比较、Assistant 评估、Chat/Streaming 接口（终端日志 PASS）。
- [ ] 归档本次原始报告/配置/日志/生成结果及必要 checkpoint，记录 SHA256，复核实际配置、源码身份及比较证据；完成维护侧阶段性源码冻结及 Git 记录。
- [ ] 完成 B09 盲评和人工 Base 质量确认（既有 B08 最终备份凭证已记录，不误列为完全缺失）。
- [ ] 正式 SFT 语料选型、固定来源/revision、许可证、语言与任务分布、训练/验证划分与污染审计、实际 Token/Mask/Padding 统计；评估大语料 RAM 与长样本过滤。
- [ ] 正式数据准备后自动生成配置及实际预算；取消独立 Performance Pilot，首20步作为同一正式任务运行检查后恢复。若变更关键精度、compile、通信或拓扑，针对变更验收。
- [ ] 审查生成质量、明确训练目标、人工签署 C08 授权；正式 SFT 尚未启动，`formal_training_authorized=false`（脚本设计）。
- [ ] C08 完整正式训练与产物独立备份，C09 正式模型评估（后续建议编号）；Phase D 正式 Chat 验收、Phase E 综合评价、Phase F 部署按路线推进。

**决策：技术验收 PASS；进入语料设计/准备 GO；启动正式 C08 NO-GO。** EXP002/003 独立验收，不继承 EXP001 训练许可。本次短程合成数据指标不作为正式训练质量或吞吐结论。
详细实测和命令见 [C01–C07 一键验收](C01_C07_pre_c08_verification.md)。

当前精简执行方案及全部命令：[C08 正式训练准备](C08_formal_sft_training.md)。不重复已通过的 C01–C07 验收；正式训练尚未开始。

## 6. 最新 Phase C 状态（2026-11-28）

D++ 正式实现、技术验收和 EXP001 全量 SFT 已完成；保留独立 SFT Trainer、全局监督 Token Mean、共享 Checkpoint/Tokenizer/模板。方案 C 仅用于以后新数据准备，不重做 formal_001。实际配置及产物见 [C08](C08_formal_sft_training.md)，当前备份、Assistant 定量评估与 D06 联合生成审核见 [C09](C09_sft_evaluation.md)。本阶段训练完成不等于 C09 质量验收完成。
