# C00 — SFT Overall Architecture Design（D+ 历史候选，已被 D++ 取代）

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

> 2026-11-27；基于 `201721.zip` 的前次源码适配设计。仅候选文档，不表示用户已冻结 D+ 或 Step06 已实现。EXP001 B08/B09 自动化完成，G3 待审核，Formal SFT 未授权。

## 1. 目标与原则

从通过质量验收的 Base Model 继承权重，训练 Assistant 响应行为；全参数 SFT，尽量复用 Step00–05，不引入 HF Trainer/TRL，不重写 GPT、BPE、DDP、Scheduler 或生成循环。核心自研、简单易懂、无冗余与无提前抽象。MiniMind 独立对话 Dataset；Nanochat Token-level Renderer；CS336 的 Mask 与评价思想；自身 Memmap/Trainer/Checkpoint。

```mermaid
flowchart TD
    A[Messages Corpus] --> B[Normalize / split / dedup]
    T[Frozen Tokenizer] --> C[Chat Renderer]
    B --> C
    C --> D[IDs + Assistant Mask]
    D --> E[Length filter / Memmap + offsets + mask]
    E --> F[SFTDataset: padding + shift + masked labels]
    F --> G[Existing DataLoader]
    H[Base checkpoint] --> I[Weights-only initialization]
    I --> J[Existing Trainer]
    G --> J
    J --> K[CE sum / global supervised token mean]
    K --> L[AdamW + native DDP + BF16]
    L --> M[SFT checkpoint]
    M --> N[Evaluator / Chat evaluation]
```

## 2. 数据与监督

统一 `messages`；初版仅 system/user/assistant，system 合并首条 user，完整对话以 assistant 结束。保留9个既有特殊标记（BOS、User/Assistant 起止、Python/Output 起止），不扩词表；正文 `encode_ordinary()`，角色 `encode_special()`。Assistant 正文和 assistant_end mask=1，其他=0。共享训练/推理 Renderer；`<|assistant_end|>` 停止，普通聊天禁用其他特殊 Token。初版不实现工具调用。

离线编码，复用 `TokenBinWriter` / `IndexedTokenCorpus`；新增逐 Token uint8 `mask.bin`，与 token 文件共享 offsets；mask 哈希、模板版本、词表及 split 身份全部纳入不可变数据 Manifest。完整对话超过容量先过滤并记录；不跨会话拼接。样本右侧 padding 到 T+1，使用合法 BOS 填充，mask=0。`input_ids=ids[:-1]`，`labels=ids[1:]`，以 `mask[1:]` 决定 `-100`，至少一个监督目标；返回 tuple `(input_ids, labels)`，PyTorch 默认 Collate。Padding 比例离线统计，实时只新增监督 Token 数与吞吐。Packing 延后实测决定。

## 3. 共享训练系统

保留 Pretrain 默认 `microbatch_mean`，SFT 使用 `global_token_mean`。PyTorch CE sum、跨累积窗口全局有效目标数 N；DDP 默认平均后梯度乘 world_size/N，再裁剪和更新。所有 rank 同步处理全局零监督并拒绝更新；单 rank 零监督不跳过 collective。Evaluator 已按有效 Token 加权，SFT PPL 仅 Assistant PPL。

纯全参数 AdamW 新建状态（覆盖所有可训练参数，Weight Tying 只分组一次）；保留历史 Muon+AdamW 模式及 scheduler。仅从 Base checkpoint 加载模型权重，核对 model config/tokenizer hash；新任务 step0/新 optimizer、RNG、数据、配置、输出目录。严格 SFT Resume 另行校验 parent checkpoint、template、dataset/Mask、optimizer、loss 模式及 RNG 等；旧 Checkpoint 兼容性需专项测试。

## 4. 预计文件及复用边界

| 新增核心文件（候选） | 职责 |
|---|---|
| `Step06_post_training/post01_conversation.py` | 格式统一、角色校验 |
| `post02_chat_template.py` | 共享 Renderer、mask、生成前缀 |
| `post03_sft_data.py` | 离线准备与身份 |
| `post04_sft_dataset.py` | 读取、padding、shift |
| `post05_sft_train.py` | 新任务初始化、共享 Trainer |
| `post06_sft_evaluate.py` | 生成评价与阶段对照 |

公共模块预计扩展 `pipeline01_configure.py`、`pipeline02_loss.py`、`pipeline03_optimizer.py`、`pipeline05_checkpoint.py`、`pipeline07_trainer.py`、`pipeline10_monitor.py`、`pyproject.toml`，并核实实际 config loader / manifest / backward compatibility。预计清单非最终补丁；保持 Step01/03/05 算法与原预训练配置、正式云端冻结发布不变。SFT 单独入口，避免强行泛化 Trainer 或重复实现训练循环。独立 SFT 配置、Test、Workflows 和阶段笔记按实施增加。

## 5. 阶段及门禁

| 阶段 | 工作 |
|---|---|
| C00 | 设计确认（当前候选） |
| C01 | Conversation corpus、清洗、split |
| C02 | Chat Template 与 mask |
| C03 | 数据持久化、Dataset、padding/shift |
| C04 | SFT objective 与全局梯度归一化 |
| C05 | Base 初始化与全参数 AdamW |
| C06 | Pipeline、monitor、checkpoint |
| C07 | 本地 overfit、strict resume、回归 |
| C08 | 真实 GPU DDP/BF16/显存/吞吐与续训验收 |
| C09 | Formal SFT（需独立授权） |
| C10 | SFT 与 Chat Evaluation |
| C11/C12 | DPO/GRPO 按需，暂不实现 |

关键测试：模板训练/推理前缀一致，mask shift、结束标记、超长与零监督，mask 文件篡改拒绝，AdamW 全覆盖；完整 batch/累积/DDP 等价，tiny overfit、strict resume、Phase A/B 全量回归。C01–C08 可与 B09 人工审核并行，正式训练不得绕过 B01 G1–G3 与操作者准入。原 Roadmap 对三组实验顺序的约束未自动改变。EXP001 验证框架、EXP002优化策略、EXP003最终聊天系统为候选目标，数据集/预算/LR/轮数待 Pilot，DPO/GRPO 不作必需项。当前未写代码、未执行 SFT 测试。
