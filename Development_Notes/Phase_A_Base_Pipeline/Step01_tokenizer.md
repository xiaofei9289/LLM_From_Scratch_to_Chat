# Step01 — Tokenizer

## 2026-11-30 — Stage05 Minimal Refactor A–G

**状态：`STAGE05_LOCAL_PASS_GPU_PENDING`**

### 1. 实施基准

- Snapshot: LLM_From_Scratch_to_Chat_20261130_140659.zip
- Commit: 6332fbd068f8c703fd2e4896d04b92e75a0449ee
- Tree: 3714a2f634a0e42f48e10960425b29dee865d7d6
- Patch: Stage05_Minimal_Refactor_20261130.zip
- MacBook 为唯一源码维护端。
- 本次记录编制时，Git Commit 和新 Snapshot 尚待完成。

### 2. 设计原则

- Minimal Refactor + Correctness Hardening。
- 保留六文件 Inference Engine 架构。
- 保留唯一自回归 Generation Loop。
- 保留自研 Prefill、Decode、Static KV Cache。
- 保留 Single Prefill、Cache Replication、Batch Generation。
- 保留 Python codecs UTF-8 增量解码。
- 不引入 Transformers Generation、vLLM 或新依赖。
- Step01 仅允许增加 tiktoken 原生 decode_batch 薄封装。

### 3. A–G 实施内容

| 项目 | 实施内容 |
|---|---|
| A | Sampling 数值正确性、索引及参数校验 |
| B | Generation、Prefill、Decode 输入保护 |
| C | Checkpoint Tokenizer Identity 和 Weight Tying 校验 |
| D | 单样本与批量文本生成逻辑复用 |
| E | 五个真实推理 Workflow 路径及身份适配 |
| F | 回归测试、跨版本验证及验收证据 |
| G | tiktoken 原生 Batch Decode |

### 4. 修改范围

- 生产源码：4 个文件。
- 测试源码：2 个文件。
- Verification Workflow：5 个文件。
- 共修改 11 个文件，新增 317 行、删除 89 行。
- 生产源码净增加 51 行，其中 Step01 增加 4 行。
- Step05 从 665 行增加至 712 行。
- 新增 41 个测试用例。
- 新增模块、删除模块、新增依赖均为 0。
- Tokenizer 词表、BPE 算法、序列化及指纹保持不变。
- Checkpoint Schema 和正式实验配置保持不变。

### 5. MacBook 本地验收

| 验收内容 | 结果 |
|---|---|
| Tokenizer / Inference 专项 | 93/93 PASS |
| Phase A/B/C | 472 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段回归 | 574 collected, 572 passed, 0 failed, 2 skipped |
| 容器 Token 跨版本比较 | 40/40 EXACT PASS |
| MacBook 跨版本推理 | 113/113 EXACT PASS |
| 真实 Checkpoint 身份 | 4/4 PASS |
| Workflow01 Loading | 19/19 PASS |
| Workflow02 Generation / Cache | 15/15 PASS |
| Workflow03 Streaming | 13/13 PASS |
| Workflow04 Batch Generation / Decode | 19/19 PASS |
| Workflow05 Quality Evaluation | 10/10 PASS |
| 真实 Workflow 合计 | 76/76 PASS |

### 6. 真实模型复验

- PyTorch 2.15.0，CPU，FP32。
- Model Parameters: 139584。
- Vocabulary Size: 1024。
- Context Length: 128。
- Checkpoint: step 50 / 100 / 150 / 200。
- 复用 outputs/verification/step04/v20261130140118。
- 复用 outputs/verification/step02/v20261130。
- 评估版本: v20261130153415。

| Step | Validation Loss | PPL |
|---:|---:|---:|
| 50 | 5.597824 | 269.838638 |
| 100 | 5.065862 | 158.517015 |
| 150 | 4.870821 | 130.428010 |
| 200 | 4.797224 | 121.173536 |

- 96 组生成结果完整，验证指标与训练历史一致。
- Cache / Full Forward 的最大 Logits 绝对误差为 2.3841858e-06。
- 原生 Batch Decode 与逐行解码文本完全一致。
- Streaming、提前关闭、独立 EOS 和窗口溢出均通过。
- 原始 Tokenizer、Dataset、Checkpoint 和训练历史未改变。

### 7. CPU 性能诊断

- No Cache: 2216.91 tokens/s。
- KV Cache: 4130.88 tokens/s。
- KV Cache 端到端加速: 1.863x。
- Batch Size=8, Batch / Cache: 25031.68 aggregate tokens/s。
- 相对 Serial / Cache 加速: 5.996x。
- 以上仅为本地小模型推理诊断，不代表 GPU 正式模型性能。
- tiktoken 原生 Batch Decode 独立性能收益尚未测量。

### 8. 源码与证据保护

- 最终源码身份: 11/11 PASS。
- 历史冻结资产: 14/14 PASS。
- Stage04 历史证据: 16/16 PASS。
- Post-Freeze 历史证据: 9/9 PASS。
- Stage05 验收日志: 10/10 PASS。
- 新评估报告: 4/4 PASS。
- 意外源码修改: 0。
- 证据目录: Verification_Evidence/Stage05/。
- Stage05 不再主动修改生产源码。

### 9. 后续边界

- CUDA/NCCL 验收仍待云端完成。
- EXP001 历史正式权重兼容性仍待独立验证。
- EXP001 历史正式成果保持冻结。
- EXP002 / EXP003 尚未授权启动正式训练。
- Stage05 完成本地冻结后进入 Stage06 独立设计审查。

---


> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 记录基准：2026-11-25 完成的 Step01 Tokenizer 实现及阶段性验证版本。核心实现依据 `LLM_From_Scratch_to_Chat_20261125_105723.zip` 中的 Step01 源码，测试及 Workflow 依据后续验收版本。本文按 Step00 已完成、Step02 尚未开始的情形整理；实现顺序由模块依赖推导，并非真实 Git 提交顺序。Git Commit ID：`14ad741`。

## 1. 阶段目标与输入输出

Step00 已提供统一的 `(split, text)` 文档流，但神经网络不能直接计算自然语言字符串。Step01 的目标是建立可复用的 Byte-level BPE Tokenizer，将文本转换为整数 Token IDs，并能够将完整 Token 序列还原为文本，为后续模型训练的数据编码建立统一规则。

- **输入：** 训练文档迭代器 `Iterable[str]`、`TokenizerConfig`（训练字符上限、单篇文档字符上限、词表大小）、产物保存路径。
- **训练输出：** `BpeTables`，包含 `vocab`（ID → bytes）、`merges`（Pair → 新 ID）、`special_token_to_id`（特殊 Token → ID）。
- **运行输出：** `ByteLevelBPETokenizer`，支持 Encoding、Decoding、Batch Encoding、Save/Load；持久化产物 `tokenizer.json` 包含词表、合并规则、特殊 Token 映射和正则表达式。
- **职责边界：** Step01 核心不负责语料下载、读取、Train/Val 划分、Memmap、训练样本构建或模型训练。由 Workflow 组织 Step00 和 Step01；核心模块本身也能使用人工文本独立运行。
- **阶段状态：** 核心实现完成；Windows 台式机就绪验证 26/26、扩展自动化测试 13/13、真实语料功能验证 11/11 均通过。按当前验收标准可结束 Step01，进入 Step02。

## 2. 设计逻辑

### 整体流程

```mermaid
flowchart TD
    A[Step00 Corpus 文档流] --> B[Workflow 筛选 Train 文档]
    B --> C[限制总字符数与单篇字符数]
    C --> D[Regex Pre-tokenization]
    D --> E[UTF-8 Bytes 与 Pre-token Frequency]
    F[初始化 256 个 Byte Tokens] --> G[建立 BPE Training State]
    E --> G
    G --> H[统计相邻 Pair Frequency 与 Position]
    H --> I{存在满足条件的 Pair 且未达词表上限?}
    I -->|是| J[选择最高频 Pair]
    J --> K[合并有效位置并注册新 Token ID]
    K --> L[局部更新 Pair 与堆]
    L --> I
    I -->|否| M[追加 Special Tokens]
    M --> N[BpeTables]
    N --> O[构建 tiktoken Encoding]
    O --> P[保存 tokenizer.json]
    P --> Q[Load 恢复 Tokenizer 与文件指纹]
    Q --> R[Encode / Decode / Batch Encoding]
    R -.-> S[未来 Step02 数据编码]
```

### 2.1 限制 Tokenizer 训练语料规模

Tokenizer 的训练目的是从具有代表性的文本中学习常见字节组合，不必使用全部模型预训练语料。当前 Python BPE 虽然优化了合并操作，但仍需在内存中保存不同 Pre-token 的统计、链表节点、Pair 位置及堆。

因此 `limited_documents()` 对传入的训练文档逐篇截取，同时满足 `doc_cap`（单篇最大字符数）和 `max_chars`（累计最大字符数）。最后一篇可以截短至剩余预算，空文本不输出。这里的字符数为 Python `len(str)`，不是 UTF-8 字节数或 Token 数。截取按输入顺序进行，不等同于随机抽样。

Workflow 只消费 Corpus 标注的 Train 文档，Validation 文档不传入训练入口。这样后续可以使用未参与本次训练的验证文本观察编解码与压缩表现；并不意味着已有显式划分的任意数据集都天然不存在泄漏。

### 2.2 建立基础 Byte Vocabulary

先把文本表示为 UTF-8 bytes。一个字节取值为 0–255，因此可以使用 256 个基础 Token 覆盖所有字节。

初始词表为 `vocab[i] = bytes([i])`。例如 `a` 对应 byte 97；中文字符通常由多个 UTF-8 字节构成，因此单个 Token 不一定对应一个完整字符。完整合法 Unicode 文本的 Token 序列可以通过解码恢复原文。

纯 Byte 编码不会因出现未见过的字符而需要 UNK Token，但序列较长；BPE 在基础词表之上学习高频组合，以减少后续模型需要处理的 Token 数量。

### 2.3 Regex Pre-tokenization 与 UTF-8 字节转换

如果直接对全文字节流执行 BPE，合并可能跨越词、标点或文档边界。当前先用统一的 `SPLIT_PATTERN_STRING` 进行正则切分，将文本分为 Pre-token，再将每个片段编码成 UTF-8 bytes。

例如 `hello hello` 被切分为 `hello` 和 ` hello`，前导空格属于第二个片段。当前规则也会将连续数字按至多两位切分，并区分字母、标点、换行与空白等类别。训练与 tiktoken 编码使用同一套正则，BPE 不跨 Pre-token 边界或文档边界合并。

### 2.4 Pre-token Frequency 与 Pair Frequency

相同 Pre-token 可能出现许多次。无需为每次出现都建立链表，先用 `Counter[bytes]` 汇总不同 Pre-token 的频率。

假设 `ab` 出现 3 次、`abc` 出现 2 次：Pair `(a,b)` 总频率为 5，`(b,c)` 为 2。一个 Pre-token 内每个 Pair 的出现次数都要乘以该 Pre-token 的频率；重叠相邻 Pair 也参与频率统计。这样可以减少重复状态，同时保留正确的频率权重。

### 2.5 BPE Merge 的基本算法

每轮从当前相邻 Pair 中选择最高频 Pair，分配新的 Token ID，其对应 bytes 为两个旧 Token bytes 的拼接。将该 Pair 的所有有效出现位置进行非重叠合并，然后重新获得下一轮的 Pair 频率。

例如训练语料 `['ab', 'abc', 'abc']`：

| 轮次 | 选中的 Pair | 频率 | 新 Token ID | 新 Token bytes |
| --- | --- | ---: | ---: | --- |
| 1 | `(97, 98)` | 3 | 256 | `ab` |
| 2 | `(256, 99)` | 2 | 257 | `abc` |

对于 `aaaaa` 的 `(a,a)`，应从左至右非重叠合并为 `[aa, aa, a]`，不能让同一节点参与两次合并。

同频时，当前实现选择 Token ID Pair 字典序较小者（堆元素为 `(-count, pair)`），而不是依赖词频表插入顺序。此规则用于保证当前实现的确定性，不要求与外部项目的 tie-breaking 一致。

### 2.6 为什么需要增量优化

朴素 BPE 每轮重新扫描全部 Pre-token 并统计所有相邻 Pair。随着语料和 Merge 次数增大，重复扫描成本高；而一次合并真正改变的只有相邻的少数边界。

当前实现将 `BpeTrainingState` 放在 `tokenizer01_bpe_core.py`，集中管理以下数据与算法操作。训练流程只调用 `pop_best_pair()` 和 `merge_pair()`，不直接操作链表或最大堆：

| 数据结构 | 职责 |
| --- | --- |
| `token` / `prev` / `next_` | 数组形式的双向链表，支持局部合并 |
| `word_of` / `word_freqs` | 节点所属 Pre-token 及其频率权重 |
| `pair_counts` | 各相邻 Pair 的加权频率 |
| `pair_positions` | Pair 出现位置的集合，定位需要修改的节点 |
| `heap` | 通过负频率模拟最大堆，快速选择当前最高频 Pair |

`BpeTrainingState` 在初始化时建立链表、Pair 频率、Pair 位置和最大堆。`pop_best_pair()` 负责选择满足最低频率的最高频 Pair；`merge_pair()` 负责合并、局部更新和堆维护。合并前删除受影响的旧边界（最多三个），合并后添加新边界（最多两个），只更新相关 Pair 的频率和位置。相同 Token 的 Pair 出现重叠时按位置排序；已失效的位置跳过。堆允许暂存旧记录，弹出时核对当前频率，并在堆增长超过阈值时重建。

这些优化改变的是计算过程，不应改变 BPE 的结果。因此测试中另设朴素参考实现，比较优化前后的词表、Merge 顺序及特殊 Token ID。

### 2.7 词表容量、停止条件与 Special Tokens

目标词表大小包含基础 Byte Tokens、BPE Merge Tokens 和 Special Tokens。默认注册 9 个特殊 Token，并在训练结束后分配 ID。

`merges_needed = vocab_size - 256 - len(specials)`。达到 Merge 数量上限、没有可合并 Pair 或最高频率低于 `min_frequency` 时停止。`min_frequency` 默认 1；实际词表可能小于目标词表。目标词表不足以容纳基础字节和特殊 Token 时拒绝训练。

当前特殊 Token：`<|bos|>`、`<|user_start|>`、`<|user_end|>`、`<|assistant_start|>`、`<|assistant_end|>`、`<|python_start|>`、`<|python_end|>`、`<|output_start|>`、`<|output_end|>`。它们是预留的边界/角色标记，不参与普通 BPE Merge。定义这些标记不代表已实现对话训练或工具调用。

### 2.8 Encoding / Decoding / Batch Encoding

训练阶段使用自己的 Python BPE，运行阶段将普通词表反转成 `bytes → token_id` 传给 `tiktoken.Encoding`，同时单独传入特殊 Token 映射和同一正则。普通 Token 的 ID 顺序提供合并 rank。

- `encode_ordinary()` 默认将特殊 Token 字面量也作为普通文本编码；`encode(..., allow_special=True)` 显式启用特殊标记识别。
- `encode()` 支持通过 `prepend` / `append` 添加已注册的特殊 Token。
- `decode()` 将完整 Token 序列恢复为文本；`decode_single_token_bytes()` 查看单 Token 原始 bytes，单个 Token 未必是合法 UTF-8 字符。
- `encode_batch()` 使用 tiktoken 的批量多线程编码接口（默认 8 线程），并对每篇文档独立添加首尾标记。

训练和编解码分离可以在掌握 BPE 算法的同时利用成熟的编解码实现。

### 2.9 Save / Load 与 Fingerprint

模型训练和推理必须使用与数据编码一致的 Tokenizer，不能只比较词表大小。因此保存完整 `vocab`、`merges`、`special_token_to_id` 和 `pat_str`。

加载时对同一份文件字节同时进行 JSON 解析和 SHA-256 计算，避免解析与指纹分别读取到不同版本的文件。`fingerprint` 只在从文件加载后设置；刚创建的 Tokenizer 对象没有自动获得保存文件的指纹。文件级 SHA-256 衡量字节身份，即使只是 JSON 末尾增加换行，指纹也会变化，并不等于语义身份。

未来 Step02 将使用保存的 Tokenizer 进行训练语料编码，并应记录与校验实际加载的 Tokenizer 身份；本阶段尚未进行 Step02 集成验证。

## 3. 技术选型与设计决策

下表记录当前实现和未采用方案；属于设计取舍，不代表所有方案均已实现或进行了性能对照。CS336/Nanochat 的具体外部版本未在本次重新核对。

| 决策主题 | 未采用方案 | 采用方案 | 选择理由 | 当前局限 |
| --- | --- | --- | --- | --- |
| 基础表示 | 字符级或词级词表 | UTF-8 Byte-level BPE | 覆盖全部字节，减少常见片段的 Token 数 | 罕见字符仍可能拆为多个 Token |
| 训练语料 | 全量预训练语料直接训练 | 总字符预算 + 单篇上限 | 控制 Python BPE 资源需求 | 顺序截取，代表性需评估 |
| Pre-tokenization | 全文直接进行 BPE | Regex 切分后统计 UTF-8 bytes | 明确边界，便于复用统一编码规则 | 切分规则限制可学习组合 |
| BPE Training | 每轮全量重新统计 | 双向链表 + Pair Position + 增量统计 + 最大堆 | 避免反复扫描未变化区域，同时学习算法优化 | 状态管理更复杂，内存仍随语料增长 |
| 同频选择 | 依赖遍历顺序 | Token ID Pair 字典序较小优先 | 明确且可复现 | 不保证与其他实现词表相同 |
| Encoding/Decoding | 全部自行实现 Python 编解码 | tiktoken | 减少重复实现，利用成熟编解码能力 | 引入第三方依赖 |
| Batch Encoding | Python 逐篇循环 | tiktoken 批量接口 | 支持多线程编码 | 实际吞吐量取决于语料和硬件 |
| 特殊 Token | 与普通 Merge 混合 | BPE 完成后独立注册 | 普通文本与结构标记分离 | 训练与推理需约定相同标记语义 |
| Save/Load | 仅保存词表大小或完全交给第三方 | 自定义 JSON + tiktoken 恢复 | 保留完整训练规则与可读产物 | 文件格式需保持兼容 |
| Tokenizer 身份 | 只比较词表大小或人工版本号 | 文件 SHA-256 | 识别实际文件字节，便于下游校验 | 格式变化也会改变指纹 |
| 模块依赖 | Tokenizer 内部直接读取 Corpus | 文档迭代器注入 + Workflow | Step01 可以独立运行 | 由调用方负责选择 Train 文档 |

## 4. 实现过程与模块职责

### 4.1 推荐实现顺序

| 顺序 | 源码 | 职责 | 主要接口 |
| --- | --- | --- | --- |
| 1 | [tokenizer00_config.py](../../Step01_tokenizer/tokenizer00_config.py) | 定义训练配置 | `TokenizerConfig` |
| 2 | [tokenizer01_bpe_core.py](../../Step01_tokenizer/tokenizer01_bpe_core.py) | 基础词表、正则切分、BPE 训练状态（链表/最大堆/局部合并）、训练结果表 | `initialize_vocab`, `pre_tokenize_text`, `BpeTrainingState`, `BpeTables` |
| 3 | [tokenizer03_train_bpe.py](../../Step01_tokenizer/tokenizer03_train_bpe.py) | 统计 Pre-token 词频、组织 Merge 循环、注册 Special Tokens | `train_bpe` |
| 4 | [tokenizer02_tokenizer.py](../../Step01_tokenizer/tokenizer02_tokenizer.py) | 构建 tiktoken 编码器、编解码、批量接口、保存与加载 | `ByteLevelBPETokenizer` |
| 5 | [tokenizer04_train_tokenizer.py](../../Step01_tokenizer/tokenizer04_train_tokenizer.py) | 限制语料规模、训练、构建及保存产物 | `limited_documents`, `train_tokenizer` |

`tokenizer01_bpe_core.py` 保存可复用的 BPE 核心数据结构与算法；`tokenizer03_train_bpe.py` 只组织训练流程并生成训练表；`tokenizer02_tokenizer.py` 只依赖核心训练结果，不依赖训练流程模块。`merge_token_pairs()` 是朴素参考工具，正式优化训练走链表局部合并，而不是调用它全量扫描。`tokenizer03_train_bpe.py` 仍导入并重新导出 `BpeTables`，兼容原有导入路径。

### 4.2 模块依赖关系

```mermaid
flowchart TD
    W[Tokenizer Workflow] --> C[Step00 Corpus]
    W --> T[tokenizer04_train_tokenizer.py]
    T --> CFG[tokenizer00_config.py]
    T --> B[tokenizer03_train_bpe.py]
    T --> E[tokenizer02_tokenizer.py]
    B --> CORE[tokenizer01_bpe_core.py]
    E --> CORE
    E --> TK[tiktoken]
    CORE --> RX[regex]
```

箭头表示直接依赖。核心 Tokenizer 不导入 Corpus 或未来 Step02；Workflow 才是跨阶段组合入口。

### 4.3 最小使用示例

```python
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer

config = TokenizerConfig(max_chars=300_000, doc_cap=2_000, vocab_size=280)
path = 'outputs/verification/step01/example_tokenizer.json'
train_tokenizer(config, iter(['hello world', 'hello tokenizer', '你好，世界']), path)

tokenizer = ByteLevelBPETokenizer.load(path)
text = 'hello 你好'
ids = tokenizer.encode(text)
assert tokenizer.decode(ids) == text
print(ids, tokenizer.fingerprint)
```

此示例不依赖 Step00，词表可因语料规模不足而提前停止。示例本身未在本次文档整理时重新执行。

实际语料任务入口：[workflow01_train_tokenizer.py](../../Workflows/Phase_A_Base_Pipeline/step01_tokenizer/workflow01_train_tokenizer.py)，负责接收 Corpus 训练文档并写入 `outputs/tokenizer.json`；阶段验收入口：[workflow02_verify_tokenizer.py](../../Workflows/Phase_A_Base_Pipeline/step01_tokenizer/workflow02_verify_tokenizer.py)，使用独立验证数据和产物路径。

## 5. 测试与验证

### 5.1 Readiness Verification（就绪验证）

**验证目的：** 在 Step00 检查基础上增加 regex、tiktoken 的导入与版本检查，以及五个 Step01 核心模块的导入验证。

验证脚本：[workflow01_check_environment.py](../../Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py)

| 项目 | 实际配置 |
| --- | --- |
| 验证日期 | 2026-11-25 |
| 操作系统 | Windows x86_64 |
| 项目目录 | `D:\01_cs336nanochat` |
| Python | 3.12.13 |
| uv | 0.11.32 |
| requests | 2.34.2 |
| pyarrow | 26.0.1 |
| pytest | 9.2.0 |
| regex | 2026.11.19 |
| tiktoken | 0.14.0 |
| 虚拟环境 | `.venv` |

执行命令：

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 1
```

`--no-sync` 用于验证现有依赖，不在检查过程中自动同步项目环境。

| 验证项目 | 实际结果 | 状态 |
| --- | --- | --- |
| Environment Verification | 17/17 | PASS |
| Import Verification | 9/9 | PASS |
| Readiness Verification | 26/26 | PASS |

终端输出摘要：

```text
Checks: 17/17 passed
Environment Verification: PASSED
Imports: 9/9 passed
Import Verification: PASSED
Total Checks: 26/26 passed
Readiness Verification: PASSED
Ready for Step01 Tokenizer testing.
```

**验证结论：** 当前环境具备执行 Step01 测试的条件；导入成功不代表具体算法正确或独立运行验证已经完成。

**验证状态：PASSED**

### 5.2 Automated Test（自动化测试）

**验证目的：** 使用人工语料、固定预期值、自动断言及朴素 BPE 参考实现，验证核心算法及训练、编解码、产物的一致性。

测试文件：[test_step01_tokenizer.py](../../Test/test_phase_A/test_step01_tokenizer.py)

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step01_tokenizer.py -v
```

| 测试阶段 | 用例数 | 实际结果 | 耗时 |
| --- | ---: | --- | ---: |
| 初始测试 | 3 | 3 passed | 0.18s |
| 扩展测试 | 13 | 13 passed | 0.29s |

| 测试函数 | 验证目标 | 实际结果 |
| --- | --- | --- |
| `test_document_limits` | 总字符预算与单篇限制同时生效 | PASS |
| `test_train_save_load` | 完整训练、保存、加载、编解码及基本批量编码 | PASS |
| `test_step01_without_other_steps` | 临时目录隔离进程中仅保留 Step01，完成独立训练与编解码 | PASS |
| `test_initialize_vocab` | 256 个基础字节 ID 与 bytes 一一对应 | PASS |
| `test_pre_tokenization` | 固定正则切分、UTF-8 转换和 Pre-token 词频 | PASS |
| `test_merge_token_pairs` | 左至右非重叠合并及空输入 | PASS |
| `test_bpe_training` | 固定预期的 Merge 顺序、禁止跨 Pre-token 合并 | PASS |
| `test_bpe_tie_breaking` | 同频 Pair 按 ID 字典序选择，不依赖文档顺序 | PASS |
| `test_bpe_reference_consistency` | 朴素版与优化版 BPE 的词表、Merge 顺序及特殊 Token IDs 一致 | PASS |
| `test_vocab_size_and_min_frequency` | 词表容量、提前停止、最低频率与非法参数 | PASS |
| `test_unicode_roundtrip` | Unicode、空文本、控制字符及单 Token bytes 拼接 | PASS |
| `test_special_tokens_and_batch` | 特殊标记识别、普通模式、首尾添加、批量与单条一致 | PASS |
| `test_tokenizer_fingerprint` | SHA-256 与文件一致，文件字节变化导致指纹变化 | PASS |

**重点验证：BPE Reference Consistency**

朴素参考实现每轮全量扫描 Pre-token 并独立计算 Pair 频率、选择和合并；优化实现使用链表、位置索引、增量更新与最大堆。测试覆盖 15 组语料 × 3 种词表大小（265、275、300）× 2 种最低频率（1、2），共 90 组对照实验。两者共享正则规则，但 Pair 统计和合并逻辑独立；正则本身另有固定预期值测试。90 组均通过，包含在 13 个 pytest 用例中，不另计为 90 个独立用例。

终端输出摘要：

```text
collected 13 items
13 passed in 0.29s
```

**验证结论：** 在当前测试覆盖范围内，未发现算法与接口错误。优化版 BPE 未改变被测场景中的训练结果；Step01 核心通过隔离运行测试。尚未由这些测试证明大规模训练性能或所有输入的正确性。

**验证状态：PASSED**

### 5.3 Functional Verification（实际功能验证）

**验证目的：** 使用 Step00 已验证的真实语料，完成 Corpus → Train 文档筛选 → BPE 训练 → 保存与加载 → Validation 编解码 → 重复训练的完整流程。验证产物独立于正式训练产物。

验证脚本：[workflow02_verify_tokenizer.py](../../Workflows/Phase_A_Base_Pipeline/step01_tokenizer/workflow02_verify_tokenizer.py)

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step01_tokenizer.workflow02_verify_tokenizer
```

#### 验证配置

| 项目 | 实际配置 |
| --- | --- |
| 验证日期 | 2026-11-25 |
| 数据集 | WikiText-2 (`wikitext-2-raw-v1`) |
| 来源 | [Hugging Face Parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet) |
| 缓存文件 | `datasets/verification/step00/downloads/train/6da3845b7f07e939/train-00000-of-00001.parquet` |
| 文本字段 | `text` |
| Seed / val_ratio | 42 / 0.1 |
| Manifest | 禁用 |
| max_chars / doc_cap | 300,000 / 2,000 |
| vocab_size | 1,024（含 Special Tokens） |
| min_frequency | 1（训练函数默认） |
| Validation 抽样 | 前 100 篇验证文档 |
| 运行设备 | CPU |
| 验证产物 | `outputs/verification/step01/tokenizer.json` |
| 重复训练 | 第二份产物写入临时目录，结束后清理 |

#### 实际语料与训练统计

| 指标 | 实际结果 |
| --- | ---: |
| Training documents used | 682 |
| Training characters used | 300,000 |
| Validation documents sampled | 100 |
| Vocabulary size | 1,024 |
| Merge rules | 759 |
| Special tokens | 9 |
| Tokenizer file size | 36,766 bytes |
| Training elapsed | 0.18s |
| Validation UTF-8 bytes | 47,783 |
| Validation tokens | 18,709 |
| Validation bytes per token | 2.5540 |
| Validation batch encoding | 5,911,216 tokens/s |
| 完整验证耗时 | 0.48s |

词表组成：`256 + 759 + 9 = 1024`。普通基础字节 ID 为 0–255，Merge Token ID 为 256–1014，Special Token ID 为 1015–1023。本次训练达到词表上限，同时恰好用完训练字符预算。

验证文本在纯字节表示下需要 47,783 个 Token，当前 BPE 编码需要 18,709 个 Token，数量减少约 60.85%。Bytes per Token 为 UTF-8 字节总数除以普通编码 Token 总数，不是字符数除以 Token 数。统计只包含 100 篇真实 Validation 文档，不包含人工样例或额外特殊 Token；不能推广到任意语言或正式训练语料。

训练耗时包含训练入口中的保存操作；完整耗时还包含读取、加载、检查与第二次训练等。批量编码吞吐量只反映这一次小批量调用，不作为正式 Benchmark 或验收门槛。

#### Tokenizer 文件指纹（SHA-256）

```text
cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e
```

#### 实际验证结果

| 验证项目（脚本输出） | 结果 |
| --- | --- |
| Training and validation texts are non-empty | PASS |
| Training character limits are respected | PASS |
| Vocabulary and merge rules are consistent | PASS |
| Save/load preserves tokenizer tables and encoding | PASS |
| Ordinary encoding round-trip | PASS |
| Batch encoding equals single encoding | PASS |
| Special tokens are consistent | PASS |
| Special token prepend/append is correct | PASS |
| Loaded fingerprint matches saved file | PASS |
| Repeated source provides identical training texts | PASS |
| Repeated training produces identical tokenizer | PASS |

终端输出摘要：

```text
Checks: 11/11 passed
Elapsed: 0.48s
Functional Verification: PASSED
```

**验证结论：** 成功复用 Step00 语料缓存路径，在实际 Corpus 划分上仅使用 Train 标签文档训练，Validation 文档用于编解码检查。训练产物可保存与重新加载，普通文本和特殊标记处理符合检查条件，批量编码与逐条编码一致。两次训练使用相同文本和配置，词表、Merge 顺序、特殊 Token ID 及文件 SHA-256 一致。该结论限定于本次输入、配置与运行环境。

**验证状态：PASSED**

### 5.4 覆盖边界与说明

已覆盖：基础 BPE 工具、优化训练算法与参考实现对照、Unicode 编解码、特殊 Token、批量接口、保存加载及文件指纹、核心模块独立运行、Step00 → Step01 真实语料集成、小规模重复训练一致性。

尚未进行：默认 20 亿字符预算及 32,768 词表规模的压力测试、跨机器/跨版本严格复现、正式语料的代表性和压缩质量评估、系统性性能 Benchmark、Step02 数据编码与产物身份的集成验证。真实语料 URL 使用 `main`，未来若需严格复现应固定 revision 并记录源文件哈希。验证脚本使用已有缓存路径，不能仅据此认定本次独立验证了外网下载或完全没有网络请求。

### 5.5 阶段验收标准与最终汇总

- [x] 当前阶段依赖满足要求，核心模块可导入。
- [x] 所有现有自动化测试通过，包含 Step01 隔离运行。
- [x] BPE 参考实现对照通过，当前测试场景下训练优化语义一致。
- [x] 真实语料训练、产物保存加载、编解码和重复训练通过。
- [x] 实际测试结果、验证配置、文件指纹和覆盖边界已记录。
- [x] 尚未开展的压力测试、性能评估和下游集成已明确，不阻碍当前阶段验收。

| 验证阶段 | 实际结果 | 状态 |
| --- | --- | --- |
| Readiness Verification | 26/26 passed | PASS |
| Automated Test | 13/13 passed · 0.29s | PASS |
| Functional Verification | 11/11 passed · 0.48s | PASS |

**阶段验收结论：PASSED（当前测试与真实语料验证范围内）。** 三类检查分别汇总，不将环境检查和实际功能检查混同为 pytest 用例。

## 6. 问题、修复与实现演进

本阶段台式机已提供的完整就绪验证、初始/扩展 pytest 测试以及 Functional Verification 均通过。下列为实际发生的测试与工具演进，不将测试覆盖不足误记为生产代码 Bug，也不补造历史 commit。

| 问题或改进项 | 原因 | 修改方案 | 复验结果 |
| --- | --- | --- | --- |
| Step00 就绪验证未包含 Tokenizer 依赖和模块 | 随阶段推进增加依赖 | 扩展 `check_environment.py` 支持 `--step 1`，保留累积检查 | 26/26 PASS |
| 初始 3 个测试对 BPE 算法覆盖不足 | 完整训练接口通过不等于每轮 Merge 正确 | 扩展 `test_step01_tokenizer.py` 至 13 项，加入 90 组朴素/优化 BPE 对照 | 13/13 PASS |
| 初始测试缺少真实语料任务验收 | 人工语料不足以验证实际 Corpus → Tokenizer 流程 | 新增 `workflow02_verify_tokenizer.py`，复用 Step00 语料缓存并保存独立产物 | 11/11 PASS |
| 需要确认小规模训练确定性 | 单次训练无法验证重复训练一致性 | 重新读取同一来源，第二次训练至临时目录，比较训练表与文件 SHA-256 | PASS |

本轮未修改 Step01 核心实现，未发现需要立即修复的核心代码缺陷。上述结论不代表没有潜在缺陷。

## 7. 阶段总结与下一步

**当前成果：** 完成独立 Byte-level BPE Tokenizer，包括训练语料预算、正则预切分、加权 Pair 统计、链表局部合并与堆优化、特殊 Token 注册、tiktoken 编解码和批量接口，以及可持久化训练规则与文件级指纹。真实语料小规模验证已生成 `outputs/verification/step01/tokenizer.json`（1,024 个 Token）。

**当前局限：** Python BPE 的内存消耗仍受不同 Pre-token 数量和位置状态影响；顺序截取训练文本不保证代表性；1,024 词表是验证配置而非正式模型选型；当前未进行大规模压力测试或性能对比。编码速度和压缩效率只作本次观测记录。

**验收结论：** Step01 达到当前阶段验收标准。当前无需进一步修改核心实现或为追求覆盖率无限扩展测试。本文基于实际上传源码、测试/Workflow 和 Windows 终端日志整理，文档生成时未重新运行测试。归档 Commit：`14ad741`。

**下一步：** 进入 Step02 — Data Pipeline。使用 Step00 提供的原始 Train/Val 文档以及 Step01 保存的 Tokenizer，统一执行编码，并逐步实现离线 Token IDs 存储、Memmap、Document/Sample/Shuffle Index、GPTDataset、X/Y 错位样本、DataLoader 与采样器。先复用小规模验证产物验证接口及 Tokenizer 身份，正式预训练前再确定最终语料和正式词表配置。
