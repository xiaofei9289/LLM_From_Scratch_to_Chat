# B03 — Corpus Selection（训练语料选择与准备）

> 2026-11-29 Minimal 维护说明：以下正文保留历史设计、命令和验收事实；旧 HTTP 下载、自定义 hf:// 输入、use_manifest 已废弃，当前操作以 [Stage00 Minimal](../Phase_A_Base_Pipeline/Stage00_HF_Download_Policy.md) 为准。历史结果不代表新版本复验。

> 日期：2026-11-25
> 基准：`LLM_From_Scratch_to_Chat_20261125_204148.zip`，另采用已更新的 B00、B02 文档。
> 前置：[B00 Overview](B00_overview.md) · [B01 Model Capability Target](B01_model_capability_target.md) · [B02 Hardware & Compute Budget](B02_hardware_compute_budget.md)
> 状态：数据来源和准备方案已设计；候选 revision 已定位，尚未下载、校验完整文件、扫描或编码正式语料。分片数量、划分参数、Epoch 为建议，实际数据清单及训练预算尚未冻结。
> 范围：保留 EXP001/002、增加 EXP003；核心语料与模型算法不变；本阶段不训练模型，不将参考权重装入自研模型。

## 1. 目标与逻辑关系

B00 确定模型，B01 确定能力目标及评价协议，B02 估计训练资源；B03 确定模型学习的原始文本、数据身份与划分。B04 训练独立 BPE 后才可获得准确的自研 Token 数，B06 据此确定正式训练预算。

```mermaid
flowchart TD
    A[参考模型训练数据] --> B[确定原始语料及版本]
    B --> C[下载、核验、统计]
    C --> D[固定数据划分]
    D --> E[Train]
    D --> F[Validation]
    D --> G[Calibration]
    D --> H[Test]
    E --> I[B04: 自研 BPE]
    I --> J[Step02: 编码 Train 和 Val]
    E --> J
    F --> J
    J --> K[实际 Token 数、样本数、利用率]
    K --> L[B06: 训练 Token 预算]
    G --> M[B07: 校准门槛]
    H --> N[B09: 最终评估]
```

区分原始文件字节数、UTF-8 文本字节数、字符数、编码 Token 数、有效预测 Token 数及累计训练 Token 数。磁盘上的文件大小不等于训练量；同一语料重复遍历会增加累计训练 Token，不增加独立文本量。两个 Tokenizer 的相同 Token 数也不等于相同原始文本暴露量。

## 2. 三组实验基准

| 项目 | EXP001 — MyModel-MiniMind | EXP002 — MyModel-Nanochat | EXP003 — Classic d20 |
|---|---|---|---:|
| 自研模型参数量 | 104,030,976 | 184,830,720 | 560,712,960 |
| 参考模型 | MiniMind2 Dense 104M | sh-lee/nanochat-d12-base 185,597,952 | 经典 d20 560,988,160 |
| 目标词表 | 6400 | 65536 | 65536 |
| Context Length 候选 | 512 | 2048 | 2048 |
| 主要语言 | 中文 | 英文 | 英文 |
| 原始语料 | pretrain_hq.jsonl | karpathy/fineweb-edu-100b-shuffle | FineWeb-Edu（历史分片/revision 待锁定） |
| 训练起点 | 独立随机初始化 | 独立随机初始化 | 独立随机初始化 |
| 累计训练预算 | 2 个数据遍历为候选，实际 Tokens 待 B04/B06 | 3,711,959,040 Tokens 为目标，资源可行性待 B07 | 候选 11,219,763,200 Tokens，资源可行性待 B07 |

## 3. EXP001 — MiniMind2 语料

### 3.1 来源核验

- 参考说明：[MiniMind2 README](https://huggingface.co/jingyaogong/MiniMind2/blob/main/README.md)，包含数据来源、文件格式、训练开销和复现方案。
- 数据仓库：`jingyaogong/minimind_dataset`。
- 文件：`pretrain_hq.jsonl`，公开文件页面约 1.63 GB，JSONL，字段 `text`。
- 候选固定 revision：`f66c92ca277fe7a71a217a1d1e8d43a84684f934`。
- [固定版本文件页面](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/f66c92ca277fe7a71a217a1d1e8d43a84684f934/pretrain_hq.jsonl) 公布的 SHA256：`82b19375460d44feb15937ea3712121b5292271cf18eb87407b6d3e27427c18b`。这是远端元数据，未进行本地文件校验。
- 官方历史说明为从匠数语料提取、整理中文短文本（以少于 512 字符为主）。部分文本源自问答类数据；保持原始 text，不添加 Chat Template 或 SFT 标签。
- 官方完整 MiniMind2 复现方案提及两轮训练；约 4B Tokens 是多阶段语料的总体描述，不能作为本次 Base Model 的确切累计预训练量。候选权重与本 revision、历史训练源码、实际 Epoch、截断及有效目标数的对应关系仍待核实。
- 仅下载预训练文件；不混入 `sft_*`、DPO、Reason 或其他后训练文件。官方 Tokenizer 训练语料也不默认引入；自研 BPE 从本实验 Train 抽取子集。
- 数据仓库页面有 Apache-2.0、CC BY-NC 2.0 等许可标签；需要进一步确认该文件对应上游语料的条款和归属，不将仓库标签直接视为整个数据的统一商业授权。

### 3.2 下载候选与初始训练量

建议使用完整原始文件，先统计、划分再编码。PowerShell（项目根目录；需联网；curl.exe 已安装）：

```powershell
$dir = 'datasets/raw/EXP001'
New-Item -ItemType Directory -Force $dir | Out-Null
$url = 'https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/f66c92ca277fe7a71a217a1d1e8d43a84684f934/pretrain_hq.jsonl'
$path = Join-Path $dir 'pretrain_hq.jsonl'
if (Test-Path $path) { throw '目标文件已存在，请先核验，不覆盖' }
curl.exe --fail --location --retry 3 --output "$path.tmp" $url
if ($LASTEXITCODE -ne 0) { throw '下载失败' }
$hash = (Get-FileHash "$path.tmp" -Algorithm SHA256).Hash.ToLowerInvariant()
if ($hash -ne '82b19375460d44feb15937ea3712121b5292271cf18eb87407b6d3e27427c18b') { throw 'SHA256 不一致' }
Move-Item "$path.tmp" $path
```

候选训练量为两次完整可训练样本遍历，而非武断设为 4B Tokens。Step02 使用跨文档样本，单篇短于 513 Tokens 不会因此被丢弃；实际文档数、Token 数、遍历规模和参考数据暴露差异在 B04/B06 统计。若参考权重训练量无法确定，报告为同来源近似规模系统对照，不宣称训练预算完全相同。

## 4. EXP002 — FineWeb-Edu 语料

### 4.1 来源核验

- [sh-lee Base Model card](https://huggingface.co/sh-lee/nanochat-d12-base)：数据集身份、训练记录与 DataLoader 补丁。
- [数据仓库](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle)：英文教育质量筛选文本的重排分片，Parquet `text` 列；仓库列表约 171 GB。
- 候选固定 revision：`4c8f30d6756da75362432a4d5569e1b229263b71`，来自[仓库公开提交](https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/commit/4c8f30d6756da75362432a4d5569e1b229263b71)。这是本次可定位的候选版本，不证明 sh-lee 历史训练使用完全相同文件版本。
- [历史 dataset.py](https://github.com/karpathy/nanochat/blob/d6d86cb/nanochat/dataset.py)：分片名 `shard_00000.parquet` 至 `shard_01822.parquet`；按本地文件排序，最后一个分片作验证，其余训练。
- [历史 dataloader.py](https://github.com/karpathy/nanochat/blob/d6d86cb/nanochat/dataloader.py)：跨文档流式拼接并添加 BOS，DDP 按 rank 分配 row group。sh-lee 训练使用其发布的目标缓冲区复制修复。自研使用预编码 Memmap 与样本索引，不要求样本顺序相同。
- [历史 tok_train.py](https://github.com/karpathy/nanochat/blob/d6d86cb/scripts/tok_train.py)：默认从 Train 读取、限制文档字符数和总字符量、目标词表 65536；默认参数不等于参考模型已证实的实际运行参数。
- 参考模型发布者记录累计 3,711,959,040 Tokens、7080 steps × 524288 Tokens/Step，历史 BPB 0.9149、CORE 0.1240。其精确下载分片数、训练/验证文件列表、历史 Tokenizer 训练数据及 meta 文件内容尚未独立核验。不能推断历史 Val 一定为 01822。
- 数据许可 ODC-By 1.0，并遵守 Common Crawl 相关条款及归属要求。

### 4.2 分批下载（候选）

| 文件范围 | 用途 |
|---|---|
| 00000–00003 | 首批下载；读取及小规模验证，属于下方正式 Train 候选的子集 |
| 00000–00079 | 初始 80 个 Train 候选分片（含首批） |
| 01822 | 本项目 Val 候选，不冒充参考模型历史 Val |
| 01820 | Calibration 候选来源 |
| 01821 | Test 候选来源 |

按仓库前部文件约 94 MB/片估算，80 片约 7.5 GB，另有三个评估来源分片约 0.3 GB；实际大小需核验。按 100B 标称总量均摊的粗略估计，80 片约 4.39B 标称 Token，非自研 BPE 的实测 Token。无需下载 171 GB 全量。高编号分片的具体可下载性在本次检索中未实际确认；下载后验证其身份。若无法下载候选评估文件，在正式训练前换用明确不重合的分片并记录版本。

推荐复用 Step00 的 `download_shards()`；在项目根目录、已同步依赖的 uv 环境执行第一批，再执行扩展命令。使用固定 revision 而非 main，缓存路径不与其他数据版本混用。

```powershell
uv run --no-sync python -c "from Step00_corpus.corpus01_sources import download_shards; u='https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/4c8f30d6756da75362432a4d5569e1b229263b71'; download_shards(u, range(4), 'datasets/raw/EXP002/4c8f30d/train', num_workers=2)"
```

第一批校验通过后扩展：

```powershell
uv run --no-sync python -c "from Step00_corpus.corpus01_sources import download_shards; u='https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/4c8f30d6756da75362432a4d5569e1b229263b71'; root='datasets/raw/EXP002/4c8f30d'; download_shards(u, range(80), root+'/train', num_workers=2); download_shards(u, [1822], root+'/val'); download_shards(u, [1820], root+'/calibration'); download_shards(u, [1821], root+'/test')"
```

现有下载器具备重试、临时文件、缓存复用，但不自动证明缓存完整或对应远端哈希；必须检查每个返回文件的 SHA256、大小及 Parquet 元数据。候选分片扩展必须避开评估分片；顺序明确并写入 manifest。B04 完成编码后，若实际 Train Token 少于预算，可从后续未保留的分片补充并重建新版本，优先保证独立文本量；若受磁盘或时间限制而重复遍历，记录重复程度。若数据已经超过目标，不需要强制全遍历；按 B06 固定训练样本顺序和累计预算，记录实际访问的数据范围。

## 5. 数据划分与隔离

| Split | 用途 | 是否参与 BPE / 模型权重更新 |
|---|---|---|
| Train | Tokenizer Training、Pretraining | 是 / 是 |
| Val | Learning Curve、Checkpoint Selection | 否 / 否 |
| Calibration | B07 Pilot 后的门槛确定 | 否 / 否 |
| Test | B09 最终能力与参考对照 | 否 / 否 |

EXP001 建议以稳定内容哈希（seed=42、原始 text 的 UTF-8 SHA256）做确定性划分，候选比例 99% / 0.5% / 0.25% / 0.25%，按文档而非 Token 计；扫描后确认每组数量和字节数足够，必要时在训练开始前修改比例并记录版本。先确定划分再训练 BPE。精确相同文本必落入同一组；不把哈希分组当作去重。保留 Train 内原始重复以接近参考语料并报告重复率；评估集内部精确去重。建议以流式方式写出四个 JSONL 文件，避免重复扫描整个语料。

EXP002 初期采用分片级划分，再检查内容级重复。Val/Calibration/Test 可从各保留分片按稳定顺序或固定哈希选取固定样本（建议先分别取 1000 篇作为评估候选，Val 可按 B06 监控成本调整）；对评估文本做精确去重与跨组检查。若与 Train 重叠，优先从评估集剔除并按确定规则补充；评估组之间同样不得重叠。校准/最终测试的 Prompt 与中文任务/CORE 数据另行固定，并检查自研训练污染。可以使用临时 SQLite 哈希表，或仅存评估哈希后流式扫描 Train；无需把所有原始文本装进内存。不声称能排除参考模型未知历史训练污染，近重复检查按实际需要另行评估。

三组自研与参考模型最终使用各自 Tokenizer 对同一原始评估文本评分，遵循 B01 BPB 协议。原生 Nanochat 历史指标复评与本项目共同 Test 对照分开报告；不要因清洗后的共同集与历史 Val 不同而直接计算历史 BPB gap。

## 6. 与现有 Step00–02 的关系

本次实际检查 `204148.zip` 内相关源码：

| 模块 | 当前功能 | B03 使用方式 |
|---|---|---|
| `corpus00_config.py` | SourceConfig，显式 train/val 或默认 manifest | 为每组实验传入独立配置 |
| `corpus01_sources.py` | 下载、解析、带标签文档流 | 复用下载和读取；明确文件列表 |
| `corpus02_reader.py` | JSONL / Parquet 分批读取 | 两种数据均可直接读取 |
| `corpus03_split_train_val.py` | 稳定哈希二划分 | 仅支持 Train/Val；四划分放 Phase B Workflow，不扩展核心接口 |
| `tokenizer04_train_tokenizer.py` | 由调用者传入训练文本及字符限制 | B04 仅从 Train 获取训练文档 |
| `Step02_data/data07_prepare_dataset.py` | BOS、分批编码、二进制、索引、版本及发布标记 | B04/B06 仅传 Train/Val；独立版本目录 |
| `data04_index_builder.py` | 全局 Token 流构建索引 | 保留跨文档采样 |

已有 `SourceConfig` 支持显式文件列表和 `use_manifest=False`。避免默认 `datasets/downloads/source_manifest.json` 覆盖正式实验的路径；不要把包含评估文件的根目录传作 Train。

示例（仅说明接口，需先实际生成所列文件）：

```python
from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents

sources = resolve_sources(SourceConfig(
    train_source='datasets/prepared/EXP001/v001/train.jsonl',
    val_source='datasets/prepared/EXP001/v001/val.jsonl',
    use_manifest=False,
    text_column='text',
    seed=42,
))
train_documents = (text for split, text in labeled_documents(sources=sources)
                   if split == 'train')
# B04 将 train_documents 传给 train_tokenizer；不传 Calibration/Test。
```

这里的 generator 过滤 Val 是正确的隔离方式，但若消费完整生成器会扫描 Val；也可直接用 `iter_documents(sources.train_files)`（传入 list）以避免扫描 Val。EXP002 使用 manifest 中明确列出的 Parquet 文件作为 Train；验证文件可用过滤后固定的 JSONL 文档，Reader 可处理两种格式。Calibration/Test 不传给 `prepare_dataset()`。

Step02 当前入口每篇添加 BOS，不自动追加 EOS。全局 Token 流跨文档切片，不提供文档间 Attention 隔离；不要求每篇达到 context_length+1。设一次索引遍历的总 Token 数为 M、上下文为 T，则样本数为 floor((M-1)/T)，单次完整样本遍历有效预测位置数为样本数×T。训练实际累计以 Global Step、Micro Batch、Gradient Accumulation 和有效目标计数为准。无限循环采样器允许重复遍历，重复不代表新增独立语料；不简单用文件大小或 Epoch 名称代替真实计数。65536 及以下实际词表可使用 uint16 存储（每 Token 2 字节），索引、元数据等另计。

## 7. 目录与产物（建议，不修改核心架构）

```text
datasets/
  raw/
    EXP001/pretrain_hq.jsonl
    EXP002/4c8f30d/{train,val,calibration,test}/
  prepared/
    EXP001/v001/{train,val,calibration,test}.jsonl
    EXP002/v001/   # 固定评估子集、训练文件清单，不重复复制全部训练 Parquet
    EXP003/v001/   # 独立数据身份与划分
  manifests/
    EXP001/v001/corpus_manifest.json
    EXP002/v001/corpus_manifest.json
    EXP003/v001/corpus_manifest.json
outputs/
  experiments/
    EXP001/{tokenizer,data}/
    EXP002/{tokenizer,data}/
    EXP003/{tokenizer,data}/
Workflows/
  Phase_B_Base_Model_Scaling/
    # 下一实施环节按需要添加 prepare_corpus / verify_corpus 脚本
```

目录名称为建议，后续具体 Workflow 确定；不要求新建 Step06。不要覆盖 Phase A 验收产物。原始下载文件保持不变；更改分片、数据划分、过滤规则、Tokenizer 或 Context Length 时生成独立版本。可将小型配置和统计报告纳入 Git，数据、大权重和生成物按已有 .gitignore 排除。manifest 至少包含：repo/revision、原始 URL、相对路径、文件大小、实际 SHA256、split、字段、划分规则/seed、过滤规则、文档数、UTF-8 字节、字符数、重复及排除统计、评估样本文件身份；编码后追加实际 tokenizer fingerprint、有效词表、BOS 数、总 Token 数、样本数及数据指纹。未知项显式标记，不填写伪造统计。

### EXP003 语料增量计划

经典 d20 使用历史 FineWeb-Edu 路线，而非直接采用当前 Nanochat 最新语料。优先核实经典 speedrun 对应 repo revision、分片名单与读取顺序；[历史发布讨论](https://github.com/karpathy/nanochat/discussions/1/) 与 [2025-10-20 社区复现报告](https://huggingface.co/richardprobe/nanochat/blob/main/README.md) 提供规模与训练预算线索，不代表已确定精确原始训练分片。若历史数据不可完整复现，记录实际版本与差异。可以复用 EXP002 已下载的不可变原始文件缓存，但 EXP003 单独冻结 manifest、Train/Val/Calibration/Test、Tokenizer 指纹、Dataset 版本与输出目录；禁止评估文本进入训练，英文共同评估集可按 B01 共享。唯一数据量与累计暴露量分开统计，不能将 11.22B Tokens 直接视作唯一语料长度。正式下载、分词与统计均留到云端。

## 8. 验证顺序与通过条件

| 阶段 | 验证内容 | 当前状态 |
|---|---|---|
| B03.1 | 数据源、候选 revision、参考训练记录 | 公开资料已核验；历史精确映射不全 |
| B03.2 | 下载文件完整、实际 SHA256、Parquet/JSONL 可读 | 待执行 |
| B03.3 | 扫描文档数、字符及 UTF-8 字节、长度分布、空文本和异常记录 | 待执行 |
| B03.4 | 稳定划分、Train/Val/Calibration/Test 精确文本隔离、评估样本哈希 | 待执行 |
| B03.5 | 冻结 manifest、许可和上游归属记录 | 待执行 |
| B04 | 仅用 Train 训练 BPE，统计实际词表、bytes/token、编码量与资源消耗 | 待执行 |
| B06 | 根据实际数据与 B02/B07 可行性确定有效预算、Steps、遍历量 | 待执行 |

建议先完成各实验语料的下载与身份核验和 B03 实施验证，再宣布 Corpus Selection 实际验收完成。B04 可以在正式 Train 列表及其身份已固定后开始；如果扩展语料，不得引入评估文本；若改变 BPE 训练文本集合，需重新记录 Tokenizer 版本，不能复用不匹配的编码数据。MiniMind2 参考权重的确切历史训练量和 sh-lee 历史分片仍为开放问题，不阻塞独立自研训练，但限制严格历史复现声明。B09 以共同评估集直接权重复评为主。

## 9. 下一步

本文交付的是 B03 数据设计，不代表数据准备已运行成功。下一实际动作：下载 MiniMind2 完整文件与 FineWeb-Edu 首批四个分片，核对文件身份与读入字段，完成正式数据扩展和划分。随后进入 B04 — Tokenizer Design：保持三套独立的自研 BPE（6400/65536/65536），基于真实 Train 数据决定字符预算、内存可行性和训练方案。没有修改 Step00–05，已按最新决策新增 EXP003。
