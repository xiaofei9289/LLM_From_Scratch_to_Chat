# B04 — Tokenizer Design（分词器设计）

> 日期：2026-11-25
> 源码基线：`LLM_From_Scratch_to_Chat_20261125_204148.zip`；采用随后修正的 B00 及更新的 B02、B03 设计。
> 前置：[B00 Overview](B00_overview.md) · [B01 Model Capability Target](B01_model_capability_target.md) · [B02 Hardware & Compute Budget](B02_hardware_compute_budget.md) · [B03 Corpus Selection](B03_corpus_selection.md)
> 状态：本地设计完成，源码接口已核对；本地功能复验待执行，正式语料准备和 Tokenizer 训练留到云端。字符预算及抽样参数是候选，不是已验证的性能配置。
> 范围：保持三组正式实验及现有 Step00–05；仅新增 EXP003，不下载完整语料，不在本地训练正式词表。

## 1. 目标和前因后果

B03 决定原始语料及隔离的数据集合；B04 从 Train 子集学习 BPE，冻结词表、Merge Rules 和特殊 Token；Step02 用同一冻结词表编码完整 Train/Val；B05 核验模型实际词表大小和参数量，B06 根据有效预测位置确定训练预算。Tokenizer 学习文本切分规则，Base Model 学习下一 Token 的条件概率，两者的训练量不等同。

```mermaid
flowchart TD
    A[B03: 固定语料与四组数据] --> B[仅从 Train 抽取代表性文档]
    B --> C[限制 BPE 训练字符量]
    C --> D[自研 Byte-level BPE 训练]
    D --> E{词表与功能验收通过?}
    E -->|否| F[调整 Train 抽样或字符预算]
    F --> B
    E -->|是| G[保存 JSON、重新加载、冻结指纹]
    G --> H[Step02: 编码完整 Train / Val]
    G --> I[B05: 模型词表大小与参数量核验]
    H --> J[B06: 实际 Token 预算]
    I --> J
```

本地完成设计和小规模功能测试；云端先完成 B03，再完成正式 BPE 及 Dataset Preparation。B05/B06 可先设计候选配置，但最终冻结必须等待正式词表及数据统计。

## 2. 三组 Tokenizer 配置

| 项目 | EXP001 — MyModel-MiniMind | EXP002 — MyModel-Nanochat | EXP003 — Classic d20 |
|---|---|---|---:|
| 自研模型目标参数量 | 104,030,976 | 184,830,720 | 560,712,960 |
| 参考模型 | MiniMind2 Dense 104M | sh-lee/nanochat-d12-base 185.60M | 经典 Nanochat d20 561M |
| 主要语言 | 中文 | 英文 | 英文 |
| Train 来源 | pretrain_hq.jsonl 的 Train 子集 | FineWeb-Edu 固定 Train 分片 | EXP003 固定 FineWeb-Edu Train 分片 |
| BPE 训练 | 自研 Python | 自研 Python | 自研 Python |
| 编解码 | tiktoken | tiktoken | tiktoken |
| 目标总词表大小 | 6400 | 65536 | 65536 |
| 基础 Byte Token | 256 | 256 | 256 |
| 特殊 Token | 9 | 9 | 9 |
| 所需 Merge 数 | 6135 | 65271 | 65271 |
| Context Length 候选（属于 Model/Data） | 512 | 2048 | 2048 |
| min_frequency | 1（现有默认） | 1（现有默认） | 1（现有默认） |

独立训练三个词表，不共享 Merge Rules，不直接引入参考 Tokenizer 或参考模型权重。保留参考模型的原生 Tokenizer，仅用于在同一原文上比较编码效率及后续 BPB。相同词表大小并不代表相同 Token 含义。

## 3. 当前 Step01 实现与设计选择

| 文件 | 职责 |
|---|---|
| `tokenizer00_config.py` | `TokenizerConfig(max_chars, doc_cap, vocab_size)` |
| `tokenizer01_bpe_core.py` | 256 个基础 bytes、9 个特殊 Token、Regex Pre-tokenization |
| `tokenizer03_train_bpe.py` | 词频统计、双向链表、Pair 位置、最大堆、局部更新 |
| `tokenizer02_tokenizer.py` | 将 BPE 字节表转成 tiktoken Encoding；编解码、JSON 保存和加载、文件指纹 |
| `tokenizer04_train_tokenizer.py` | 接收文档流，限制字符数，调用 BPE，保存产物 |

继续采用自研 Byte-level BPE 训练算法 + tiktoken 快速编解码。默认 Regex 对三组保持一致；它按 Unicode 字母连续片段匹配，中文连续汉字可能进入同一个较长 Pre-token，数字按 1–2 位切分。BPE 不跨 Regex 片段或文档合并。中文较长 Pre-token 可能增加训练状态内存，并学习不同长度的字节组合；不预先改为按单个汉字或第三方中文分词，先实测编码效率、长片段分布和资源消耗。Byte-level 基础词表覆盖全部 256 字节；单个 token 不一定是合法 UTF-8 字符，完整 token 序列必须无损还原原文。

当前 `train_bpe()` 的 `min_frequency` 默认 1，而 `TokenizerConfig` 并未暴露该字段；保持现有入口，不传不存在的配置参数。词表大小在训练算法中是上限：若 Pair 耗尽或低于频率门槛，会提前结束。正式实验要求实际词表达到目标，否则扩大/调整 Train 样本、重训新版本；不补无意义 token 或静默修改模型词表。任何改变目标词表的决策须回到 B00/B05 重新核验。

## 4. BPE 训练语料与资源预算（候选）

只使用 B03 已冻结的 Train，不读取 Val、Calibration、Test 作为 BPE 训练样本。先划分再抽样。参考模型历史 Tokenizer 训练样本的精确身份及字符量尚未确认，本项目以下参数是独立设计，不声称复现其原始词表。

| 参数 | 本地功能验证（三组） | EXP001 云端初始候选 | EXP002/003 云端初始候选 |
|---|---:|---:|---:|
| max_chars | 300,000（上限） | 5,000,000 | 10,000,000 |
| doc_cap | 2,000 | 10,000 | 10,000 |
| vocab_size | 1,024（上限） | 6,400 | 65,536 |
| 抽样 seed | 42（Workflow 负责） | 42 | 42 |
| 扩容候选 max_chars | 不要求 | 10M、20M | 20M、40M |

上表字符量是保守的分档探测方案，不保证达到目标词表或语言质量。正式训练采用同一套目标词表；不同字符预算的 BPE 试验不属于新增模型预训练实验。若仍不足，可在云端内存和时间可承受时进一步扩容，记录原因；若当前算法不可行，再评估优化，而非事先替换自研实现。

当前默认 `max_chars=2_000_000_000` 不应直接用于正式实验；纯 Python BPE 虽然流式统计文档，但随后会在内存中维护不同 Pre-token 的 bytes、链表节点、Pair 计数与位置集合以及堆，内存不只取决于总字符数。中文 UTF-8 字节量通常大于字符数，实际 RAM 与字符量也并非线性关系。逐档记录训练耗时、进程峰值 RSS、实际字符数/UTF-8 字节数、不同 Pre-token 数（诊断时另行统计）、实际 Merge 数和词表大小。资源检查未通过时停止扩大；正式配置必须以云端实测为准。BPE 主要依赖 CPU、RAM，不必占用昂贵的 GPU。

`limited_documents()` 按输入顺序截取每篇文档的前 doc_cap 个字符，再截取累计剩余字符量。它不是随机抽样器，且限制只应用于 Tokenizer 训练，不应用于完整 Dataset 编码。seed 不属于 `TokenizerConfig`。建议在 Phase B Workflow 事先从 Train 生成可追溯的确定性样本流：EXP001 按稳定内容哈希筛选、EXP002 按固定分片名单分配字符配额并确定性筛选文档，避免只消费排序后的前几个分片。记录 seed、哈希规则、文件及文档身份、顺序、配额、实际消耗量；若配额不足可在 Train 内确定性补充，不引入其他 split。不把完整语料放进列表，不做全语料内存 shuffle。最终保存抽样 manifest 和必要的样本文件，便于重现。

## 5. 特殊 Token 与词表边界

保留源码现有顺序，不增加 PAD/EOS，不把参考 Tokenizer 的 ID 硬编码进自研实现：

| Special Token | EXP001 完整词表 ID | EXP002 完整词表 ID |
|---|---:|---:|
| `<\|bos\|>` | 6391 | 65527 |
| `<\|user_start\|>` | 6392 | 65528 |
| `<\|user_end\|>` | 6393 | 65529 |
| `<\|assistant_start\|>` | 6394 | 65530 |
| `<\|assistant_end\|>` | 6395 | 65531 |
| `<\|python_start\|>` | 6396 | 65532 |
| `<\|python_end\|>` | 6397 | 65533 |
| `<\|output_start\|>` | 6398 | 65534 |
| `<\|output_end\|>` | 6399 | 65535 |

ID 仅在词表准确达到目标时成立，运行时总是调用 `encode_special()` 或读取映射。普通文本使用 `encode_ordinary()`，字面出现的特殊标记仍作为普通文字编码；只有显式的特殊 Token 接口才插入标记。Step02 当前入口每篇仅前置 BOS，不自动追加 EOS；跨文档采样不提供文档间 Attention 隔离。预训练无需 Chat Template；其余特殊 Token 为后续阶段保留，不代表当前模型已学习对应功能。Step05 默认 `stop_at_eos=False`，不应假设当前存在独立 EOS。

65536 个连续 ID 的最大值是 65535，而非 65536。三组均可使用当前 Step02 的 uint16（2 bytes/token）存储；其 dtype 选择条件为 `len(tokenizer.vocab) <= 65536`。编码前校验词表连续、特殊 ID 唯一及最大 ID；训练入口要求模型 `vocab_size` 与实际词表大小一致。

## 6. 编码效率与验收

在各自语言的固定 Val 或专用开发评估样本上，用自研和参考 Tokenizer 对同一原始 UTF-8 文本进行无损普通编码，排除人为插入的特殊 Token。Test 不用于调整 Tokenizer。参考 Tokenizer 实际取得、版本校验与适配在云端落实；本阶段不声称已经加载。

| 指标 | 计算或检查方式 |
|---|---|
| 词表完整性 | 目标词表准确、ID 连续、256 bytes 完整、Merge 顺序及 bytes 一致 |
| Round-trip | `decode(encode_ordinary(text)) == text`，覆盖中文、英文、数字、换行、emoji、组合字符、特殊标记字面量 |
| 批量一致性 | batch 与逐条编码完全一致 |
| Bytes/token | 总原文 UTF-8 bytes / 总普通 token 数；不平均逐文档比率 |
| Tokens/document | 总普通 token 数 / 文档数，另记录长度分布 |
| 编码速度 | 同样文本和环境下记录 tokens/s、bytes/s、线程数；分别报告训练耗时和编码耗时 |
| 可复现性 | 相同固定文档顺序、配置、源码和环境，比较词表、Merge 顺序及 JSON 指纹 |
| 产物身份 | 保存 JSON 后重新加载，记录实际 SHA256、配置、Regex 和样本 manifest |

Bytes/token 较高通常表示编码较紧凑，不等价于语言模型质量较高；不要求两个语言间的压缩率一致，也不提前规定必须优于参考 Tokenizer。BPB 还需要模型的预测 NLL，属于 B09，不是单独的 Tokenizer 指标。Step02 编码完整语料时另行记录每个 split 原文 bytes、普通 Token、BOS 数量、总 Token、样本数与有效预测位置；B06 依据实际数据决定预算。

## 7. 本地功能验证（无需正式语料）

在项目根目录、已同步依赖的 uv 环境执行：

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step01_tokenizer.py -v
```

该测试覆盖算法与朴素参考实现一致性、字符限制、独立性、提前停止、Unicode round-trip、特殊标记与指纹。另可在独立目录运行下列轻量示例，确认中英文走相同接口，不下载任何数据，不覆盖 Phase A 产物。示例为内置文本的功能烟测，不是 B03 真实语料统计或正式压缩基准；词表允许小于 1024。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer

cases = {
    'EXP001': (['春天到了，公园里的树木长出新叶。', '植物需要阳光和水分。'],
               ['中文测试，123 😊', '<|bos|> 是普通文字']),
    'EXP002': (['Plants need sunlight and water.', 'The garden is full of trees.'],
               ['A new sentence, 123 😊', 'Literal <|bos|> marker']),
}
with TemporaryDirectory() as root:
    for exp, (train_docs, val_docs) in cases.items():
        path = Path(root) / exp / 'tokenizer.json'
        cfg = TokenizerConfig(max_chars=300_000, doc_cap=2_000, vocab_size=1024)
        train_tokenizer(cfg, iter(train_docs), path)
        tok = ByteLevelBPETokenizer.load(path)
        ids = [tok.encode_ordinary(text) for text in val_docs]
        assert tok.encode_batch(val_docs) == ids
        assert [tok.decode(row) for row in ids] == val_docs
        assert set(tok.vocab) == set(range(len(tok.vocab)))
        assert 265 < len(tok.vocab) <= cfg.vocab_size
        assert tok.encode_special('<|bos|>') not in ids[-1]
        assert tok.fingerprint is not None
        print(exp, len(tok.vocab), tok.fingerprint, 'PASS')
```

Phase A 真实语料 Workflow `Workflows.Phase_A_Base_Pipeline.step01_tokenizer.workflow02_verify_tokenizer` 使用 WikiText 和 300,000 字符上限、1024 目标词表；其输出路径固定为旧验收目录，若需要再运行，应确保不覆盖需保留的历史产物（例如在隔离项目副本执行）。后续开发 Phase B 专属 Workflow 时，复用其验证逻辑，增加正式目标词表检查、抽样 manifest 和独立输出目录。不修改已验收的 Phase A 脚本。本次环境缺少 tiktoken，未执行 Python Tokenizer 测试；上述是待用户本地执行的方案，并非新一轮通过记录。

## 8. 云端执行与产物组织

按 B03 完成原始语料版本核验、划分和抽样后，使用现有 `train_tokenizer(config, documents, output_path)`。`documents` 仅由冻结 Train 抽样文件生成。例如 `iter_documents()` 读取由 Workflow 准备的 JSONL 样本；文件名为后续设计路径，并非当前已生成的文件。

```python
from Step00_corpus.corpus02_reader import iter_documents
from Step01_tokenizer.tokenizer00_config import TokenizerConfig
from Step01_tokenizer.tokenizer04_train_tokenizer import train_tokenizer
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from pathlib import Path

# 示例 EXP001 初始云端候选；EXP002 使用其独立样本及配置。
path = Path('outputs/experiments/EXP001/tokenizer/v001/tokenizer.json')
if path.exists():
    raise FileExistsError(path)
config = TokenizerConfig(max_chars=5_000_000, doc_cap=10_000, vocab_size=6400)
train_tokenizer(config, iter_documents('datasets/prepared/EXP001/v001/bpe_train_sample.jsonl'), path)
tokenizer = ByteLevelBPETokenizer.load(path)
if len(tokenizer.vocab) != config.vocab_size:
    raise ValueError('实际词表未达到目标，调整 Train 样本后使用新版本重训')
# 继续执行完整验收，再记录 manifest 并将产物发布为可用于 Step02 的冻结版本。
```

建议三组独立保留：

```text
outputs/experiments/
  EXP001/tokenizer/v001/
    tokenizer.json
    tokenizer_manifest.json
    verification.json
  EXP002/tokenizer/v001/
    tokenizer.json
    tokenizer_manifest.json
    verification.json
  EXP003/tokenizer/v001/
    tokenizer.json
    tokenizer_manifest.json
    verification.json
```

manifest 记录实验号、语料 manifest 的身份、抽样规则/seed、实际字符和字节量、配置、实际词表、特殊映射、Regex、源码/依赖版本、运行时间、峰值 RAM、JSON SHA256。只有完整验收通过才允许 Step02 使用；候选失败产物与冻结产物区分，换词表必须用新 Dataset 版本重编码并重新核验 Checkpoint 对应关系。Calibration/Test 的文本不作为 BPE 数据。

EXP003 复用 EXP002 的 BPE 配置设计和初始资源探测策略（10M 字符、doc_cap 10000、seed 42；候选扩容 20M/40M），但从 EXP003 自己冻结的 Train manifest 抽样并独立训练。65536 词表对应最大 ID 65535，特殊 token 规则与 EXP002 相同，不等于共享 Merge Rules。产物使用 `outputs/experiments/EXP003/tokenizer/v001/`；最终词表、资源与 Dataset 身份待云端验收。

## 9. 本地与云端阶段状态

| 工作 | 本地 | 云端 |
|---|---|---|
| 设计及源码接口核验 | 已完成 | 复用 |
| 小规模 Tokenizer 功能复验 | 待执行 | 环境迁移后复验 |
| 完整语料下载、划分与统计 | 暂缓 | B03 |
| 正式 6400 / 65536 BPE 训练及资源测试 | 不执行 | 待执行 |
| 参考 Tokenizer 加载和同集编码对照 | 不强制 | 待执行 |
| 正式词表冻结、完整 Train/Val 编码 | 不执行 | 待执行 |

B04 本地设计完成不等于正式 Tokenizer 已训练或通过验收。B05 — Model Scaling 已落实 YAML 候选模型配置并完成 Meta Device 参数量核验；本地锁定环境复验仍待执行。正式词表通过 B04 云端验收后再确认参数量。随后进入 B06 配置和本地 Workflow 开发。仅新增 EXP003，不覆盖 Phase A 冻结记录。
