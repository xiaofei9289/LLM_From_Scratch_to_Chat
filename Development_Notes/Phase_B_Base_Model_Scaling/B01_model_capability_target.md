# B01 — Model Capability Target

> 日期：2026-11-25
> 状态：融合版能力目标与评估设计；新参考对象与候选架构已确定，具体评估样本、参考权重身份及阈值待核验和冻结。
> 基准：`LLM_From_Scratch_to_Chat_20261125_202315(1).zip`；[B00 Overview](B00_overview.md)；[Project Roadmap](../Project_Roadmap.md)。
> 范围：仅制定 Base Model 能力目标与评估协议，不修改 Step00–05，不额外增加三组之外的实验，不开始训练。

## 1. 目的与前因后果

Phase A 已证明训练和推理流水线正确，但 139,584 参数的 EXP000 仅是工程验收模型。Phase B 使用相同的核心实现训练具备基础语言能力的模型。B01 先定义能力边界、对照对象和评价方法，使后续语料、训练预算和评估有明确目标。

```mermaid
flowchart TD
    A[B00: 三组正式实验] --> B[B01: 能力目标与评价协议]
    B --> C[B02–B06: 资源、数据、Tokenizer、配置]
    C --> D[B07: Pilot 与校准阈值]
    D --> E[B08: 正式预训练]
    E --> F[B09: 固定评估集与协议]
    F --> G{Base Model 达到能力门槛?}
    G -->|是| H[按语言与能力选择 SFT 候选]
    G -->|否| I[分析瓶颈并记录未达标结论]
    I --> C
```

## 2. 三组实验及能力边界

| 实验 | EXP001 — MyModel-MiniMind | EXP002 — MyModel-Nanochat | EXP003 — Classic d20 |
|---|---|---|---:|
| 自研模型理论参数量 | 104,030,976 | 184,830,720 | 560,712,960 |
| 参考 | MiniMind2 Dense 104M Base | sh-lee Nanochat d12 185.60M Base | 经典 Nanochat d20 561M Base（权重身份待锁定） |
| 语言 | 中文为主 | 英文为主 | 英文为主 |
| 语料路线 | MiniMind `pretrain_hq.jsonl` | FineWeb-Edu | FineWeb-Edu（历史 revision 待核验） |
| 自研词表目标 | 6400 | 65536 | 65536 |
| FFN Dimension | 2048 | 4096 | 5184 |
| Context Length | 512（候选） | 2048 | 2048 |
| 训练 Token 预算 | 待核实参考权重训练量 | 目标 3,711,959,040；可行性待 B02/B07 | 候选 11,219,763,200；待 B07 |
| 训练起点 | 独立随机初始化 | 独立随机初始化 | 独立随机初始化 |

三组保留自研 GQA、SwiGLU、Weight Tying 与 Muon + AdamW；不是彼此的控制变量 Scaling 实验，也不要求达到或超过官方所有指标。候选参数量为 104,030,976 / 184,830,720 / 560,712,960；实际训练词表确定后在 B05 复验。

必需能力：目标语言的可读性、基本语法、文本续写、主题相关性、短程连贯性，避免明显无意义循环。诊断能力：基础知识、常识选择、简单上下文理解。复杂数学、代码、工具调用不是本轮达标要求；指令遵循与多轮对话属于 Phase C/D。

EXP001 关注中文叙述、说明文及日常场景；EXP002、EXP003 关注英文叙述、解释性文本及日常场景。均使用原始文本前缀，不套 Chat Template，不要求模型以 Assistant 身份作答。

## 3. 参考对象与当前证据

### 3.1 MiniMind2

- [官方项目](https://github.com/jingyaogong/minimind)；[模型卡](https://huggingface.co/jingyaogong/MiniMind2)；[预训练权重页面](https://huggingface.co/jingyaogong/MiniMind2-Pytorch/blob/3ae695f97f30e1ec3feef26eafd8b8d5b594e315/pretrain_768.pth)。
- 2026-11-25 核对：[官方配置](https://huggingface.co/jingyaogong/MiniMind2/blob/main/config.json) 列出 6400 词表、768 hidden size、16 层、8 Q heads / 2 KV heads、head_dim 96、FFN 2048、共享词嵌入；官方说明标称 Dense 104M。`pretrain_768.pth` 在 MiniMind2-Pytorch 仓库文件列表中公开列出。上方链接为候选历史 revision；具体权重 SHA256、下载可用性和对应训练源码仍待确认。
- 只使用预训练权重，不使用 full_sft、zero、RL 或 Chat 权重。[MiniMind2 版本说明](https://huggingface.co/jingyaogong/MiniMind2/blob/main/README.md) 将 `pretrain_hq.jsonl`（约 1.6GB）列为预训练语料；约 4B Tokens 属于多阶段总体训练描述，不能当作 Base Model 的预训练预算。确切数据 revision、Epoch、有效 Token 数及历史预训练长度待核实；自研 512 Context Length 为候选。
- 当前仅核对配置、说明及公开权重列表；未下载、校验或加载二进制。实际评估前固定完整 repo revision、源码、官方 Tokenizer 及配置，校验哈希并完成加载与有限 logits 检查。参考模型通过独立评估适配器运行，不能直接用自研 Loader 加载不兼容权重。
- 未确认可对齐的公开 Base BPB 或能力分数，不填入虚构指标；以实际同集复评为准。

### 3.2 Nanochat — sh-lee d12

- [模型卡及公开权重](https://huggingface.co/sh-lee/nanochat-d12-base)。2026-11-25 核对：社区 Nanochat Base Model，非 Karpathy 本人权重；选择它替代 Miniseries v1 d12，原因是训练身份和原生权重更齐全。
- 发布者记录：185,597,952 参数，12 层、768 hidden size、6 Q/KV heads、65536 词表、2048 context、MHA、ReLU²、非共享权重。自研方案保留 GQA/SwiGLU/Weight Tying，采用 FFN 4096 以接近总参数预算（184,830,720，约低 0.41%）。详细配置与参数推导见 B00。
- 训练记录：FineWeb-Edu（`karpathy/fineweb-edu-100b-shuffle`），3,711,959,040 Tokens（7080 × 524288），Muon + AdamW、BF16、2 × A100 80GB PCIe、约 3.6 小时。历史 BPB 0.9149、CORE 0.1240（22 项任务，随机基线归零），不是普通准确率或本项目实测结果。
- 参考源码 `d6d86cb` + `course_patch.diff`；原生文件 `base_checkpoints/d12/model_007080.pt`、`meta_007080.json`（同目录）、`tokenizer/tokenizer.pkl`、`tokenizer/token_bytes.pt`。MIT 权重许可；数据归属与条款另行遵守。
- 下载后固定完整 revision、文件 SHA256、源码 Commit 和补丁，检查配置、Tokenizer、依赖与权重加载，使用对应源码的 `scripts.base_eval` 复评。序列化文件只从经核验的可信来源加载；使用独立适配器，不将参考权重直接装入自研模型。当前未实际下载、加载或复评，准确训练/验证分片及历史评估配置待核实。
- 直接权重对照为主；如不能复评，说明原因，不将历史报告当成同集实测。旧 Miniseries v1 指标不再作为 EXP002 正式基线，也不预设两个历史 CORE 版本等价。无需新增正式训练实验。

## 4. 评价指标及公平性

| 评价层面 | 指标 | 判读方式 |
|---|---|---|
| 学习过程 | Train Loss、Validation Loss、PPL | 同一模型同一 Tokenizer 的趋势；评估固定验证样本 |
| 跨词表预测能力 | BPB（Bits Per Byte） | 同一原始 UTF-8 文本、相同预测覆盖与边界口径 |
| 编码效率 | bytes/token、tokens/document | 固定原文，特殊 Token 单独计数 |
| 语言表达 | 固定 Prompt 的续写评分、重复率 | 同语言、同题、统一协议；比较分布而非精选案例 |
| 任务能力 | 中文基础任务；英文 CORE（参考源码版本） | 中文任务与英文 CORE 不直接横比 |
| 资源效率 | 训练 tokens/s、bytes/s、耗时、FLOPs、显存 | 同硬件、精度等才适合直接归因比较 |

### 4.1 Loss 与 PPL

Loss = 有效预测位置负对数似然的均值（自然对数），PPL = exp(Loss)。两者观察模型学习是否有效；不同 Tokenizer 对同一文本的分割不同，不能直接横比 PPL。评估使用 eval 模式、无梯度、有效位置加权聚合，不能直接平均不同长度的 batch mean。

### 4.2 BPB

BPB = sum(NLL_i) / (ln(2) × scored UTF-8 bytes)。只计入与实际评分原文对应的 Token NLL 及原文字节。特殊标记不计入分子或分母；各模型使用自身词表。

优先用短文档完整评分：规定各模型合法的起始上下文（BOS 或等价约定），确保原始文本可无损编码、所有原文字节均有对应预测；如果无法统一首 Token 或长文档边界，则建立各词表共同的可评分字节区间，明确未评分区域，不混用分母。文本需适配双方实际 Context Length。保留每文档 NLL、字节数、评分 Token 数及排除原因。总体 BPB 按总 NLL / 总字节计算，不平均逐文档 BPB。

### 4.3 Tokenizer 编码效率与训练暴露量

在同一批原文上记录 UTF-8 字节、有效文本 Token 数、bytes/token、编码耗时；特殊 Token 独立计数。相同训练 Token 数不代表相同原始文本暴露量。正式训练记录累计有效预测 Token、累计文本字节（含重复暴露，按可记录口径）、文档数与遍历量；不能准确记录的项注明不可用。总参数量接近也不等于 FLOPs 相同；权重共享不消除 LM Head 计算，EXP002 自研 MLP 更宽，必须单独测量资源效率，不归因为单组件优势。

## 5. 评估数据与生成协议（建议设计）

B03 明确 Train / Val / Test 的实际数据版本；评估原文、Prompt、标准答案在正式训练前冻结并保存哈希。Val 用于监控与选择 Checkpoint；另设校准数据用于 B07 确定门槛；最终 Test 不用于选择训练配置或阈值。与自研训练数据至少做精确文本重复检查，必要时检查近重复；参考模型训练污染不可确认则标明。

每个语言建议先建立 20 条固定续写 Prompt：普通句子、叙事、说明文本、上下文延续各 5 条。这是本项目建议的低成本评估规模，不是官方协议。最终样本与来源在训练前确定。示例（不代表模型输出）：

| 类别 | 中文 Prompt 示例 | 英文 Prompt 示例 |
|---|---|---|
| 普通句子 | 春天到了，公园里的树木 | Early in the morning, the streets |
| 说明 | 植物生长需要阳光，因为 | Plants need sunlight because |
| 叙事 | 她走进图书馆，准备 | She walked into the library to |
| 上下文延续 | 他把钥匙放在桌上，随后 | He left the keys on the table and then |

固定 Greedy（temperature 不适用）与随机采样（建议 temperature=0.8、top_k=40，seed=42）。每个 Prompt 一条 Greedy、一条随机样本；共 40 条/模型/Checkpoint，Greedy 为主评价，Sampling 为补充，分开汇总。若六个模型均可用，主要对照共 240 条；不默认对所有中间 Checkpoint 重复人工评分。记录完整 Prompt、输出、采样参数、Seed、生成 Token 数、UTF-8 字节数、停止原因及模型身份；不挑选最优结果替代全量结果。统一原始 Prompt 文本及 BOS 语义，生成不强制跨词表共享随机数流。为避免等 Token 长度带来的文本长度偏差，建议按 UTF-8 字节预算 256（中文）/384（英文）进行同语言比较，截断仅在完整字符边界；同时保留安全生成 Token 上限 256、EOS 停止和原始输出，并报告提前结束。B07 确认这些配置可执行后锁定，不根据最终 Test 调参。

人工评价：每条续写分别对语言可读性、语法、主题相关性、短程连贯性、非退化生成打 0/1/2 分（0=明显失败，1=部分可用，2=基本满足）。非退化生成重点看无意义循环与乱码，不把自然重复词一律视为错误。尽量隐藏模型名称、随机顺序，使用相同评分人和口径，报告每维均值、分布及明显失败比例。可将 Adjacent Repeat、Distinct-1/2 作为辅助诊断，不把跨词表 Token 指标当作直接可比质量分。评分阈值在 B07 用校准样本确定，不接触最终 Test。

| 评分维度 | 0 分 | 1 分 | 2 分 |
|---|---|---|---|
| 可读性 | 基本不可读 | 部分可读 | 大体可读 |
| 语法 | 严重错误 | 有明显错误 | 基本自然 |
| 主题相关性 | 明显无关 | 部分相关 | 延续原意 |
| 短程连贯性 | 混乱断裂 | 部分连贯 | 基本连贯 |
| 非退化生成 | 严重循环或乱码 | 有明显重复或退化 | 无明显异常 |

每条满分 10 分。阈值以目标语言能力、校准数据和可获得参考模型表现共同确定，不能仅按 Pilot 表现降低门槛。

## 6. 任务 Benchmark

EXP001：建议在同一套独立中文样本中增加基础常识选择和短文本理解；使用 Base Model 候选续写的条件似然或明确的统一打分规则，不要求生成指令式答案。具体公开数据集、版本、样本量和长度归一化规则在 B03/B07 固定。初期作为诊断，避免把不匹配的高难任务变成强制门槛。

EXP002：优先复用 sh-lee 参考模型对应 `d6d86cb` 的 CORE 评估实现，固定评估代码版本、任务清单、数据、few-shot 示例与顺序、评分及随机基线归一化。发布者报告为 22 项任务；实际清单和评估配置需核验。只跑子集则明确标为子集任务结果，不称为完整 CORE，也不直接比较 0.1240。历史验证 BPB 0.9149 同理，只有数据及评分一致时才可量化差距。

EXP003：采用与 EXP002 一致的英文原文评分协议，参考经典 d20 的对应历史 CORE 版本；不要直接比较不同版本 CORE 或将 SFT 权重作为 Base。2025-10-20 [社区历史报告](https://huggingface.co/richardprobe/nanochat/blob/main/README.md) 仅作为间接历史记录；未锁定原始 Base 权重与评估 revision，不把该报告指标冒充原作者实测。若无法获取适用 Base 权重，注明对照降级。三组都评估固定文本的 BPB、生成及训练资源，互不作为单变量规模实验。

## 7. Base Model Quality Gate 与选择规则

| 门槛 | 判定 |
|---|---|
| G1 工程正确性 | 训练稳定、产物身份一致、Checkpoint 可恢复、配置可追溯；必要时复验真实规模续训与推理 |
| G2 预测学习 | 固定验证集 Loss/PPL/BPB 有限，较随机初始化有实质改善；无明显训练异常或仅训练集改善的退化 |
| G3 语言质量 | 固定测试样本达到 B07 预先确定的最低人工评分与失败率要求；有基本语法、主题及连贯性 |
| G4 对照报告 | 三组分别完成量化、定性和资源分析；参考缺失明确降级，不捏造或冒充直接对比 |

G1–G3 是单个模型进入 SFT 的门槛，G4 是 Phase B 实验报告的要求。参考分数作为比较目标，不是绝对及格线。B07 在不查看最终 Test 的情况下，将最低改善幅度、人工评分与失败率数值及 Checkpoint 选择规则写入实验配置或评估协议，正式训练前冻结。若 Pilot 不足以制定可信数值，先完善校准，不将未定门槛视为已通过。

Checkpoint 选择规则：Initial 用于学习基线，Intermediate 用于学习曲线，固定 Token 预算结束的 Final Checkpoint 是主要对照，按 Val 预先定义规则选出的 Best Validation Checkpoint 为补充。最终 Test 不参与选择。若正式训练提前终止，明确标记未达到预算，不当作匹配预算的 Final。

| 状态 | 判定 |
|---|---|
| Training Completed | 达到预定训练预算，产物及日志完整，G1 通过 |
| Benchmark Completed | 三组结果和 G4 对照报告完整，缺失对照明确标记 |
| SFT Ready | 单个模型满足 G1–G3 及目标语言要求 |

B09 完成三组实验与报告；至少一个模型满足目标语言及 G1–G3，才选择其进入 Phase C。若多个模型合格，按下一阶段语言需求、实际质量和资源选择，不默认所有模型都做 SFT。未达标则记录结果及原因，必要时返回数据或预算设计，不修改最终 Test 门槛来宣称成功。

## 8. 本阶段交付及后续依赖

- 本文明确三组实验身份、目标语言、Base Model 能力边界及评价设计。
- 参考模型文件已在公开页面列出，但均未实际下载加载或复评。具体版本、训练语料及评估协议仍有待核实。
- 20 Prompt × 2 解码模式是本轮采用的低成本评估设计；具体题集、采样细节和门槛仍待 B07 前后按独立校准数据冻结，当前不是最终 Test 清单。
- 不修改核心模型算法、不更新原冻结 Tag；仅按决策新增 EXP003。
- 下一阶段 B02 — Hardware & Compute Budget：针对已选 104.03M / 184.83M 模型评估显存、吞吐、训练成本与可行性。

| 阶段 | 待落实 |
|---|---|
| B02 | 显存、吞吐、预算可行性；FP32 对照、BF16 AMP 与参考训练条件差异 |
| B03 | 参考语料与版本、Train/Val/Calibration/Test、去重；检查短文档与固定长度切片的适配性 |
| B04/B05 | 独立 BPE 实际词表与精确参数统计 |
| B06 | 有效 Token 预算、训练配置、Checkpoint 选择细则 |
| B07 | 参考权重加载及评估协议试跑、独立校准与阈值冻结 |
| B08/B09 | 正式训练和固定协议评估，产出报告及 SFT 准入决策 |
