# C00 — SFT 总体架构（D++ 独立任务流水线 + 公共基础设施）

**基准：** `LLM_From_Scratch_to_Chat_20261127_201721(1).zip`；用户已报告 EXP001 B08 预训练完成。正式训练产物收集、最终权重备份、B09 Base Model 质量评估与人工放行仍待证据。此补丁仅为维护分支上的 Phase C/D 最小可运行候选，不改动云端冻结 B0614 release，不宣布正式 SFT 已授权或完成。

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

**不需要新的 BaseTrainer/AbstractTrainer。** 公共工具物理位置暂不迁移；仅 4 个已存在 Python 公共文件增加向后兼容接口（loss、optimizer、checkpoint、inference loader）。既有 scheduler、evaluator、data loader、monitor、DDP runtime 均复用。Step06 的核心及数值评估不依赖 Step07；Step07 单向依赖 Step06 对话协议。Phase C 代码候选可独立开发验证，正式训练须等 B09 通过并确认 SFT 数据和预算。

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

只支持全参数 SFT、文本 messages、固定长度右 padding、无 packing、Native DDP/FP32 或 BF16 AMP。FP32 主权重及梯度通信，单节点共享文件系统；不使用 GradScaler。可选 compile/native GQA 等由已有 TrainingConfig 控制，但尚无 Phase C CUDA 证据，pilot 默认关闭。SFT 不预先引入 DPO/GRPO、LoRA、工具调用、API/Web、自动历史截断、复杂 packing。禁止将 pilot 配置称为正式训练配置。

详见 [C01–C07 实现笔记](C01_C07_sft_implementation.md) 与 [D00](../Phase_D_Chat_Pipeline/D00_chat_engine.md)。
