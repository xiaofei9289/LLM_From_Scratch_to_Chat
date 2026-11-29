# Step00 — Corpus

> 2026-11-29 Minimal 维护说明：以下正文保留历史设计、命令和验收事实；旧 HTTP 下载、自定义 hf:// 输入、use_manifest 已废弃，当前操作以 [Stage00 Minimal](Stage00_HF_Download_Policy.md) 为准。历史结果不代表新版本复验。

> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 记录基准：2026-11-25 完成的 Step00 Corpus 实现及阶段性验证版本。核心实现以 1006 版源码为基础，测试与 Workflow 按最终验收版本记录。本文按“目前仅完成 Step00”的情形整理；实现顺序由模块依赖推导，并非真实 Git 提交顺序。Git Commit ID：`166f239`（阶段性验收）；笔记修订见 `14ad741`。

## 1. 阶段目标与输入输出

Tokenizer 训练和模型预训练都需要原始文本。原始语料可能来自本地文件、目录或网络，文件格式和 Train/Validation 划分方式也可能不同。为了让后续阶段不必重复实现这些逻辑，先建立独立的 Corpus 模块，将不同来源统一为带 `train` / `val` 标签的文档流。

- **输入：** 本地路径、URL、Manifest 与 `SourceConfig`。
- **输出：** `ResolvedSources`（本次任务确定的文件列表与读取、划分规则）以及 `(split, text)` 文档迭代器。
- **职责边界：** 只负责原始语料的获取、读取与划分；不负责 BPE 训练、Token IDs、Memmap、训练样本构建或模型训练。
- **阶段状态：** 核心实现完成；Windows 台式机就绪验证、扩展自动化测试（10/10）与 Functional Verification（5/5）均已通过；Step00 可验收结束，准备进入 Step01。

## 2. 设计逻辑

### 整体流程

```mermaid
flowchart TD
    A[SourceConfig / Manifest] --> B[确定语料来源]
    B --> C[获取本地或网络文件]
    C --> D[ResolvedSources]
    D --> E{是否已有独立 Validation 文件列表?}
    E -->|是| F[分别流式读取 Train / Val 文档]
    E -->|否| G[流式读取原始文档]
    G --> H[基于 seed 和文本哈希划分]
    F --> I[按 train_limit / val_limit 输出文档]
    H --> I
    I --> J[统一文档流: split, text]
    J -.-> K[未来: Tokenizer 训练]
    J -.-> L[未来: 模型训练数据准备]
```

### 2.1 确定语料来源

首先需要确定本次任务使用哪些语料文件。不能把数据源固定在读取器中，也不应在 Python 模块导入时读取 Manifest，否则配置变化或清单生成时机可能影响任务行为。

因此，通过 `SourceConfig` 定义来源、文件筛选规则、文本字段、分隔符、验证集比例与随机种子；在任务启动时由 `resolve_sources()` 解析。启用 Manifest 且清单存在时，使用清单中的 Train/Val 来源。

### 2.2 获取文件

原始语料可能是本地单文件、目录或 HTTP(S) URL，需要统一转换为本地文件路径。

- 本地目录：按照 pattern 筛选文件并排序，保证稳定的读取顺序。
- 网络文件：使用 URL 哈希区分缓存目录，避免不同 URL 的同名文件相互覆盖；先写入 `.tmp` 文件，下载成功后改名；失败时清理临时文件并重试。
- Parquet Shards：提供按编号生成 URL 的下载工具，支持单线程或多线程下载。

最终将文件列表及读取规则封装为 `ResolvedSources`。该对象固定本次任务的文件列表与配置，并不意味着文件内容本身不可修改。

### 2.3 统一文档读取

不同文件格式需要不同的解析方式，但下游只需要文本，因此设计三个 Reader，并通过 `iter_documents()` 统一调用。

| 格式 | 读取方式 | 设计原因 |
| --- | --- | --- |
| TXT | 分块读取，按 delimiter 划分文档 | 避免读取整个文件，并处理跨块分隔符 |
| JSONL | 逐行解析 JSON，取指定文本字段 | 每行可独立读取 |
| Parquet | 使用 PyArrow 按 batch 读取指定列 | 避免将整张表加载到内存 |

Reader 只负责返回原始文本，不决定 Train/Val 标签。流式读取降低整体内存需求，但 TXT 单篇超长文档仍可能占用较多内存。

### 2.4 判断是否已有 Train/Validation 划分

模型预训练需要训练集与验证集。若数据源已经提供独立划分，应保留原有划分；否则需要自行划分。

当前采用两条路径：

- `val_files is not None`：分别读取训练集和验证集，不再次划分。
- `val_files is None`：调用 `split_documents()`，逐篇计算 `seed + 文本` 的 SHA-256 哈希，将哈希前四字节转换为 `[0, 1)` 的分数；分数小于 `val_ratio` 划入验证集，否则划入训练集。

例如，`val_ratio=0.2` 表示期望约 20% 的文档进入验证集，并不保证恰好 20%。同一 seed 下完全相同的文本具有相同的划分结果，且不需要预先加载或打乱全部文档。对于数据源已提供的独立划分，仍需另行检查跨集合重复文本。

### 2.5 输出统一文档流

`labeled_documents()` 将读取与划分逻辑整合，逐篇输出 `(split, text)`，支持 `train_limit` / `val_limit` 限制各集合输出的文档数量。`val_limit=0` 时只输出训练文档。

例如：

```python
("train", "hello")
("train", "world")
("val", "validation")
```

### 2.6 为后续阶段提供统一接口

当前阶段只实现原始语料模块。未来 Step01 的 Workflow 可只消费训练文本；Step02 的 Workflow 可同时消费 Train/Val 文档，用于模型训练数据准备。Corpus 不需要了解这些阶段的具体实现，下游也不应重新实现原始语料解析和划分规则。

## 3. 技术选型与设计决策

以下记录当前设计及其未采用方案，不代表所有备选方案均已实现或测试。

| 决策主题  | 未采用方案               | 采用方案                 | 选择理由      | 当前局限       |
| ----- | ------------------- | -------------------- | --------- | ---------- |
| 语料归属  | Step01/Step02 各自读取  | 独立 Corpus + Workflow | 避免重复实现与耦合 | 需要调用方组织流程  |
| 数据源解析 | Import 时读取 Manifest | 运行时解析                | 配置更加灵活    | 调用方需要显式解析  |
| 文档读取  | 全量加载                | 流式读取                 | 降低内存占用    | 不便直接随机访问   |
| 数据划分  | 全量 Shuffle          | 文本哈希                 | 流式处理、可复现  | 比例不完全精确    |
| 已有划分  | 重新划分                | 保留原有划分               | 尊重原始划分    | 需要额外检查数据泄漏 |

## 4. 实现过程与模块职责

### 4.1 推荐实现顺序

| 顺序 | 源码 | 职责 | 主要接口 |
| --- | --- | --- | --- |
| 1 | [corpus00_config.py](../../Step00_corpus/corpus00_config.py) | 定义配置与解析结果 | `SourceConfig`, `ResolvedSources` |
| 2 | [corpus02_reader.py](../../Step00_corpus/corpus02_reader.py) | 实现 TXT/JSONL/Parquet 流式读取 | `iter_txt_documents`, `iter_jsonl_documents`, `iter_parquet_documents`, `iter_documents` |
| 3 | [corpus03_split_train_val.py](../../Step00_corpus/corpus03_split_train_val.py) | 实现确定性文档划分 | `split_documents` |
| 4 | [corpus01_sources.py](../../Step00_corpus/corpus01_sources.py) | 实现本地/网络来源、下载、Manifest，并整合 Reader 和 Split | `list_local_files`, `download_file`, `download_shards`, `get_source_files`, `resolve_sources`, `labeled_documents` |

先定义输入输出契约，再实现能够独立工作的 Reader 和 Split，最后由 Sources 整合这些功能。Reader 和 Split 彼此独立，二者的实现顺序可以互换；文件编号不等于开发顺序。

### 4.2 模块依赖关系

```mermaid
flowchart TD
    S[corpus01_sources.py] --> C[corpus00_config.py]
    S --> R[corpus02_reader.py]
    S --> P[corpus03_split_train_val.py]
```

箭头表示直接依赖。Corpus 核心代码不依赖其他 Step。

### 4.3 最小使用示例

假设 `datasets/raw` 中已有支持格式的原始语料文件：

```python
from Step00_corpus.corpus00_config import SourceConfig
from Step00_corpus.corpus01_sources import resolve_sources, labeled_documents

config = SourceConfig(
    train_source="datasets/raw",
    use_manifest=False,
    val_ratio=0.2,
    seed=42,
)
sources = resolve_sources(config)

for split, text in labeled_documents(
    train_limit=3, val_limit=2, sources=sources
):
    print(split, text[:100])
```

上述代码是 Corpus 的最小使用示例，用于理解核心接口的调用方式，不会训练 Tokenizer 或生成训练数据文件。完整的真实语料功能验证由 [workflow01_verify_corpus.py](../../Workflows/Phase_A_Base_Pipeline/step00_corpus/workflow01_verify_corpus.py) 完成，具体过程与结果见第 5.3 节；跨阶段集成验证留到对应阶段完成后进行。

## 5. 测试与验证

### 5.1 Readiness Verification（就绪验证）

#### 验证目的

在执行 Corpus 功能测试之前，确认项目运行环境满足当前阶段要求，并验证核心模块能够正常导入。

#### 验证脚本

[workflow01_check_environment.py](../../Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py)

#### 验证环境

| 项目 | 实际配置 |
| --- | --- |
| 验证日期 | 2026-11-25 |
| 操作系统 | Windows x86_64 |
| Python | 3.12.13 |
| uv | 0.11.32 |
| requests | 2.34.2 |
| pyarrow | 26.0.1 |
| pytest | 9.2.0 |
| 虚拟环境 | `.venv` |

#### 执行命令

获得下方完整 17/17 通过记录时，使用的是重命名前的目录：

```powershell
uv run --no-sync python Workflows\step00_environment_validation\check_environment.py --step 0
```

当前目录结构下的复验命令（上方旧路径仅用于历史记录，不再执行）：

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 0
```

目录重命名后，尚无使用新路径的完整运行日志；此前的通过结果保留为实际历史记录。

#### 实际验证结果

| 验证项目 | 结果 | 状态 |
| --- | --- | --- |
| Environment Verification | 13/13 passed | PASS |
| Import Verification | 4/4 passed | PASS |
| Readiness Verification | 17/17 passed | PASS |

#### 终端输出

```text
Checks: 13/13 passed
Environment Verification: PASSED

Imports: 4/4 passed
Import Verification: PASSED

Total Checks: 17/17 passed
Readiness Verification: PASSED
Ready for Step00 Corpus testing.
```

#### 验证结论

当前项目运行环境满足 Step00 的测试要求，四个核心模块均能够正常导入。

就绪验证已完成，可以进入自动化正确性测试。本次验证尚不代表 Corpus 具体功能的正确性。

验收状态：**PASSED**

### 5.2 Automated Test（自动化测试）

#### 验证目的

使用人工构造的语料、自动断言及模拟 HTTP 响应，验证 Corpus 核心组件及模块之间衔接的正确性。

#### 测试文件

[Test/test_phase_A/test_step00_corpus.py](../../Test/test_phase_A/test_step00_corpus.py)

#### 执行命令

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step00_corpus.py -v
```

#### 测试演进记录

| 测试阶段 | 用例数量 | 实际结果 | 耗时 |
| --- | --- | --- | --- |
| 初始自动化测试 | 3 | 3 passed | 0.16s |
| 扩展自动化测试 | 10 | 10 passed | 0.31s |

#### 最终测试结果

| 测试函数 | 验证内容 | 结果 |
| --- | --- | --- |
| `test_explicit_train_val` | 已有数据划分与文档读取 | PASS |
| `test_deterministic_split` | Reader 与 Split 集成 | PASS |
| `test_manifest` | Manifest 解析 | PASS |
| `test_parquet_reader` | Parquet 读取 | PASS |
| `test_split_reproducibility` | 划分正确性与可复现性 | PASS |
| `test_download_file` | 文件下载 | PASS |
| `test_download_cache` | 缓存复用 | PASS |
| `test_download_retry` | 下载失败重试 | PASS |
| `test_download_retry_exhausted` | 重试耗尽后的处理 | PASS |
| `test_download_shards` | 多线程下载 | PASS |

#### 终端输出

```text
collected 10 items
10 passed in 0.31s
```

#### 验证结论

2026-11-25，在 Windows 台式机项目环境中完成全部 10 项自动化测试，所有测试均通过。

当前测试覆盖范围内未发现功能错误。

网络下载相关测试采用模拟 HTTP 响应；真实语料获取及实际语料处理见第 5.3 节 Functional Verification。

验证状态：**PASSED**

助手隔离复验（2026-11-25，仅供参考）：从 1006 源码包解压 `Step00_corpus/` 与对应测试后，初始 3 项用例通过（Python 3.13.5）。本人 Windows 台式机验收以本节扩展测试与第 5.3 节为准。

### 5.3 Functional Verification（实际功能验证）

#### 验证目的

使用真实语料验证 Corpus 的完整处理流程，包括数据源解析、文件获取、Parquet 读取、Train/Validation 划分、文档完整性、缓存复用以及可复现性。

#### 验证脚本

[workflow01_verify_corpus.py](../../Workflows/Phase_A_Base_Pipeline/step00_corpus/workflow01_verify_corpus.py)

#### 执行命令

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step00_corpus.workflow01_verify_corpus
```

#### 验证配置

| 项目 | 配置 |
| --- | --- |
| 验证日期 | 2026-11-25 |
| 数据集 | WikiText-2 |
| 数据来源 | Hugging Face |
| 下载 URL | [WikiText-2 raw train Parquet](https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet) |
| 文件格式 | Parquet |
| 文件大小 | 6,357,543 bytes |
| Seed | 42 |
| Validation Ratio | 10% |

本次使用 URL 中的 `main` 分支，未固定数据集 revision，也未记录原始文件的 SHA-256。下方指纹为文档流指纹，并非原始 Parquet 文件指纹。若未来需要严格复现，应固定数据集 revision 并记录原始文件哈希。

#### 实际语料统计

| 数据划分 | 文档数量 | 字符数量 |
| --- | --- | --- |
| Train | 21,425 | 9,833,932 |
| Validation | 2,342 | 1,059,058 |
| Total | 23,767 | 10,892,990 |

实际 Validation 文档比例：9.85%。

实际比例与预设比例存在轻微差异，符合确定性哈希划分的设计预期：支持流式处理；相同文档、相同 Seed 与划分配置得到相同归属；新增文档不改变已有文档归属；实际比例接近预设但不保证完全相等。

#### 文档流指纹（SHA-256）

```text
f3666997da7fdb27d7aa18eb21ba1aa54ba380b62c5296bbb25966cad5858d87
```

#### 实际验证结果

| 验证项目 | 结果 |
| --- | --- |
| Source files are non-empty | PASS |
| Train and validation are both non-empty | PASS |
| Document and character totals are preserved | PASS |
| Repeated resolution leaves source files unchanged | PASS |
| Document stream is reproducible | PASS |

#### 终端输出

```text
Checks: 5/5 passed
Elapsed: 4.43s
Functional Verification: PASSED
```

#### 验证结论

Corpus 成功处理真实 Parquet 语料，完成文档读取、数据划分及统一文档流输出。重复解析时缓存文件保持不变，重复读取时文档流指纹一致。

本次真实语料验证未发现功能错误。

验证状态：**PASSED**

### 5.4 覆盖边界与说明

已覆盖：本地文件读取、模拟 HTTP 下载与缓存重试、Parquet 读取、确定性划分与可复现性，以及 WikiText-2 真实语料获取和端到端文档流处理。

验证边界：本次 Workflow 成功取得真实语料文件，但终端日志未独立区分首次网络下载与已有缓存命中。重复解析时文件信息保持不变，支持缓存复用的判断，但不能单独证明没有发出任何网络请求。自动化测试已通过模拟 HTTP 响应验证下载和缓存逻辑。

尚未进行（不阻碍当前阶段验收）：超大规模语料压力测试、长期网络稳定性测试、性能 Benchmark；跨 Step 集成验证留到对应阶段完成后进行。

### 5.5 阶段验收标准与最终汇总

- [x] 初始 3 项自动化测试可脱离其他 Step 独立运行（助手环境）；扩展后的 10 项测试在本人项目环境中全部通过。
- [x] 本人项目环境中现有测试全部通过，并记录实际结果。
- [x] 通过适用测试或真实语料示例确认本阶段输入输出符合契约（Functional Verification）。
- [x] 明确当前需要补充的测试，以及可以暂留后续验证的能力。
- [x] 已记录验证过程中的工具调整和测试覆盖改进；最终运行日志未发现待修复的功能测试失败项。

#### Step00 最终阶段验收

| 验证阶段 | 实际结果 | 状态 |
| --- | --- | --- |
| Readiness Verification | 17/17 passed（重命名前） | PASS |
| Automated Test | 10/10 passed · 0.31s | PASS |
| Functional Verification | 5/5 passed · 4.43s | PASS |

**阶段验收结论：PASSED**

三类验证分别检查运行条件、代码正确性和实际任务可用性，不合并为 pytest 用例数量。初始 3 项测试的演进记录见第 5.2 节。新目录下的就绪验证可按第 5.1 节命令复验；未覆盖的能力见第 5.4 节。

## 6. 问题、修复与实现演进

按仅完成 Step00 的情形，不将尚未开发的 Step01/Step02 双向依赖或下游训练入口的历史问题写成本阶段已发生的 Bug。独立 Corpus 与运行时 Manifest 解析作为当前设计决策记录在第 3 节。

本节同时记录工具修复、验证方式改进和测试覆盖演进，并不将所有改进项视为核心代码缺陷。

| 问题或改进项 | 原因 | 处理方案 | 复验结果 |
| --- | --- | --- | --- |
| 环境脚本 ROOT 路径定位 | 脚本移动至 Workflows 的二级子目录，原有定位只到 Workflows | `check_environment.py` 使用 `Path(__file__).resolve().parents[2]` | 重命名前项目环境检查通过，正确识别项目根目录 |
| 环境验证与模块导入分别执行 | 需要重复执行命令 | 合并到 `check_environment.py`，先检查环境，再检查四个核心模块 | 17/17 passed |
| 初始自动化测试覆盖不足 | 原有 3 项未覆盖 Parquet、哈希划分独立验证及下载相关逻辑 | 扩展 `Test/test_phase_A/test_step00_corpus.py` 至 10 项 | 10/10 passed · 0.31s |
| 缺少真实语料功能验证 | 人工语料与模拟 HTTP 不足以验证真实语料的完整处理流程 | 新增 `workflow01_verify_corpus.py`，使用 WikiText-2 Parquet 验证 | 5/5 passed · 4.43s |

以上改进均属于 2026-11-25 的开发与验收过程。目前最终运行日志未显示待修复的 Corpus 功能测试失败项。目录重命名后的完整就绪验证记录仍可补充；核心代码未因上述验证工具改进而要求修改。

## 7. 阶段总结与下一步

**当前成果：** 完成独立 Corpus 模块，提供可复用的原始语料来源解析、流式读取、Train/Val 划分与标签文档流接口。就绪验证（17/17）、扩展自动化测试（10/10）与 Functional Verification（5/5，WikiText-2）已在本人 Windows 台式机通过。

**当前局限：** 哈希划分比例为近似值（本次实际 Val 比例 9.85% vs 预设 10%）；已有 Train/Val 可能存在重复文本；流式 TXT 读取仍受单篇文档长度影响；尚未进行超大规模压力测试与性能 Benchmark。

**验收结论：** Step00 按当前阶段验收标准通过（依据已记录的实际日志）。归档 Commit：`166f239`；笔记修订：`14ad741`。建议按第 5.1 节使用新目录路径补一次完整就绪验证。不将代码完成或单次验证等同于永不存在缺陷；剩余压力/稳定性测试可后续补充，不阻碍进入 Step01。

**下一步：** 进入 Step01 Tokenizer 的设计与实现。Tokenizer 核心模块接收文档迭代器，由后续 Workflow 连接 Corpus 与 Tokenizer；不让 Step01 核心实现依赖具体语料来源。
