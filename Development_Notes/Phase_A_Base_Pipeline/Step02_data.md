# Step02 — Data Pipeline

## 2026-11-30 — Stage02/04 Post-Freeze Correctness

**状态：`POST_FREEZE_LOCAL_PASS_GPU_PENDING`**

本节记录 113923 冻结版本之后的局部正确性修复，
不重新开启 Stage00–04 架构重构。

### 实施基准

- Snapshot：LLM_From_Scratch_to_Chat_20261130_113923.zip
- Base Commit：54ceea9149030fc91b6ff761a94cc8dc719040b2
- Patch：Stage02_Stage04_Post_Freeze_Correctness_Patch_v2_20261130
- 仅修改四个项目文件：两个生产源码、两个测试文件。
- 149 insertions，25 deletions。
- 无新增依赖，保留原有文件权限。

### 正确性修复

- Step02：拒绝非法 Shuffle Sample ID、
  非法 Sample Index 文档位置和反向文档范围；
  增加整数 dtype 与数组维度检查。
- 保留 Memmap、索引格式、Dataset Fingerprint、
  Cyclic Sampler 和 data08 并行编码。
- Step04：复用 run_on_main 传播 Rank 0 验证
  Loader 初始化异常；Loader 仍只保留在 Rank 0。
- 保留 build_dataloaders 原有调用接口。
- 不修改 BaseTrainer、Checkpoint Schema、
  模型架构、优化器算法及正式实验配置。
- SFT 入口类似的初始化风险留待 Stage06 独立审查。

### MacBook 最终技术验收

| 项目 | 结果 |
|---|---|
| 专项测试 | 55/55 PASS |
| 新增测试 | 18/18 PASS |
| Phase A/B/C | 431 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段回归 | 531 passed, 0 failed, 2 skipped |
| Trainer/SFT 跨版本 | 6/6 EXACT PASS |
| Pretraining Entry 跨版本 | 6/6 EXACT PASS |
| 真实语料 Workflow | 10/10 PASS |
| 最终源码身份 | 4/4 PASS |
| 历史冻结资产 | 14/14 PASS |
| Checkpoint SHA256 回验 | 4/4 PASS |
| 意外文件变更 | 0 |

Python 3.12.13，PyTorch 2.15.0。
Training、Evaluation、Serving 三套独立环境验收。

### 真实 WikiText 复验

- CPU FP32，139584 参数，词表 1024，上下文 128。
- Effective Batch 8，200/200 steps，204800 tokens。
- Validation Loss：6.932615 → 4.797224。
- Final PPL：121.173536。
- Final Train Loss：4.7184。
- Final Grad Norm：0.7607。
- 与 113923 基准在日志显示精度下完全一致。
- 四个 Checkpoint 成功重新加载。
- 原始 Dataset 和 Tokenizer 指纹保持不变。
- Workflow 10/10 PASS，耗时 4.74s。

验证输出：
`outputs/verification/step04/v20261130140118`

最终 Checkpoint SHA256：
`766b1b9230ab9716e2f024bf7b54b672b8920a8bc8ef545119f0dc7231d467e7`

### 验收边界

- MacBook 本地技术验收通过。
- 本记录编制时 Git Commit 与新快照待完成。
- CPU 精确一致性不替代 CUDA/NCCL 验收。
- 历史正式 Base/SFT 权重兼容性仍待独立验收。
- EXP001 历史正式结果及冻结资产保持不变。
- 不构成 EXP002/EXP003 正式训练授权。
- 不将验证权重本体纳入 Git。

证据目录：
`Verification_Evidence/Post_Freeze_Correctness/`

---


> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 验收日期：2026-11-25。核心设计参考 `LLM_From_Scratch_to_Chat_20261125_105723.zip`；模块文件名以当前仓库 `Step02_data/` 为准（`data00`–`data06`）。测试和功能验证依据实际运行通过的脚本及终端输出。Git Commit ID：`14ad741`。不将模块依赖推导视为真实提交顺序。

## 1. 阶段目标与输入输出

Step00 已提供统一的带 Train/Val 标签的文档流，Step01 已提供经过验收的 BPE Tokenizer。Step02 将文本转换成可供 GPT 预训练使用的整数张量，并将编码结果持久化，避免每次训练重新编码文本。

- 输入：带标签的文档流、已训练的 `tokenizer.json`、`DataConfig`（文档数量上限、Context Length、输出目录、Tokenizer 路径）。
- 中间产物：Token Bin、Document Offsets、Metadata、Document/Sample/Shuffle Index。
- 输出：`GPTDataset` 提供长度为 T 的 X/Y；DataLoader 提供形状为 `[B,T]`、类型为 `torch.int64` 的 X/Y Batch。
- 职责边界：不定义 GPT、计算 Loss、执行反向传播或更新模型参数。上游 Corpus 和 Tokenizer 不依赖 Step02；底层数据存储、索引与采样可用人工 Token IDs 独立验证。

## 2. 整体设计逻辑

```mermaid
flowchart TD
    C[Step00 Corpus: split, text] --> E[Data Preparation]
    K[Step01 Tokenizer] --> E
    E --> B[普通文本编码 + BOS]
    B --> W[Binary Writer: Train / Val]
    W --> S[Token Bin + Offsets + Metadata]
    S --> M[Indexed Token Corpus / Memmap]
    M --> I[Document / Sample / Shuffle Index]
    M --> D[GPTDataset]
    I --> D
    D --> X[Sample: X and Y]
    X --> L[DataLoader]
    L --> A[Training Batch: B x T]
    A -.-> G[Step03 GPT / Step04 Training]
    K --> H[Tokenizer SHA-256]
    H --> S
    I --> P[发布 _SUCCESS]
```

### 2.1 编码和数据存储

1. 从 Corpus 获取 `(split, text)`，复用确定性的划分规则。
2. 逐批编码文档，保留 split 标签；为每篇文档添加 BOS，不追加 EOS。编码接口只保留当前数据准备实际使用的 BOS 语义。
3. 将 Token IDs 按 Train/Val 分别写入磁盘，并记录每篇文档的起止边界。
4. 词表大小不超过 65,536 时使用 uint16，否则使用 uint32；写入时拒绝负数、超范围 ID 和非整数 ID 等已测试的非法值。
5. Metadata 记录 Token 数、文档数、存储类型和本次编码使用的 Tokenizer SHA-256。
6. 使用 NumPy Memmap 打开语料及索引，避免将整个 Token 文件或索引主动加载至 Python 内存。

### 2.2 三种 Index 与连续 Token Packing

| Index | 职责 |
| --- | --- |
| Document Index | 决定逻辑文档排列顺序；不改变磁盘上的原始文档顺序。 |
| Sample Index | 以逻辑文档位置及文档内偏移记录每个 Sample 的边界。 |
| Shuffle Index | 决定 Dataset 对外暴露的 Sample 顺序。 |

当前策略是 Document-Indexed Continuous Token Packing：保留物理文档边界，但将文档视作连续逻辑 Token 流。Train 构建索引时进行 Shuffle，Validation 不进行 Shuffle。数据准备默认构建一轮文档索引。

例如，三个文档分别为 `[0,1,2]`、`[3,4,5,6,7]`、`[8,9,10,11,12]`，当 T=4、不打乱时：

| Sample | X | Y |
| --- | --- | --- |
| 0 | 0,1,2,3 | 1,2,3,4 |
| 1 | 4,5,6,7 | 5,6,7,8 |
| 2 | 8,9,10,11 | 9,10,11,12 |

每个 Sample 读取 T+1 个 Token，X 取前 T 个，Y 取后 T 个。样本数量为 `floor((N-1)/T)`，其中 N 是逻辑 Token 流长度（N 至少为 T+1）。相邻样本在参考读取序列中共享一个边界 Token，但各自的预测目标区间不重叠。

当前不强制每个 Sample 从 BOS 开始，也不提供文档间独立 Attention Mask；跨文档上下文属于本项目采用的训练数据设计，不是本次验证遗漏。

### 2.3 DataLoader 与采样

- `build_dataloader`：有限遍历，适合 Validation；调用 PyTorch DataLoader，可控制 `drop_last` 和 Worker 数量，不重复实现 DistributedSampler。
- `InfiniteCyclicBatchSampler`：训练时按固定 Dataset 顺序无限循环，始终返回完整 Batch，跨越尾部时回到开头。例如 3 个 Sample、B=2，连续 Batch 为 `[0,1]`、`[2,0]`、`[1,2]`。
- `start_position` 可用于恢复采样起点；有限和循环 DataLoader 都使用独立 `torch.Generator`，避免建立迭代器改变全局 Torch RNG。
- spawn Worker 通过路径和配置重新打开 Memmap，而不是序列化全部语料内容；已验证 0 与 2 Worker 的输出一致。
- 本阶段验证采样位置与随机状态隔离，严格断点续训还需 Step04 对模型、优化器、训练状态进行端到端验证。

### 2.4 Dataset 版本与身份

每次构建使用新的版本目录，禁止 `prepare_dataset` 覆盖已存在的目录。全部必需索引构建成功后才创建 `_SUCCESS`。训练语料不足时不发布；验证语料不足时允许跳过验证索引。失败可能保留未发布版本目录，不能把目录存在等同于准备成功。

Tokenizer SHA-256 用于将训练数据与实际编码规则关联。变更 Tokenizer 或 Context Length 时，应准备匹配的新 Dataset 版本。当前不可变策略约束准备入口，不代表操作系统层面文件无法被外部手动修改。下游训练与推理的身份校验留到对应阶段验收。

## 3. 技术选型

| 设计主题 | 当前方案 | 理由与取舍 |
| --- | --- | --- |
| 语料来源 | 独立 Step00 Corpus | 消除双向依赖、复用划分规则。 |
| Tokenization | 离线批量编码 | 一次编码，多次训练；需要额外磁盘空间。 |
| 数据组织 | Document-Indexed Continuous Packing | 保留文档边界并提高 Token 利用率；允许跨文档。 |
| 存储 | NumPy Binary + Memmap | 支持按需访问，避免全量主动读入内存。 |
| 索引 | Document / Sample / Shuffle | 将物理存储、逻辑切片和采样顺序解耦。 |
| 训练 Batch | Infinite Cyclic Batch Sampler | 避免固定顺序下尾部样本长期被丢弃；不是每轮重新随机排列。 |
| 数据版本 | 独立目录 + `_SUCCESS` | 避免准备入口覆盖已发布数据，便于复现。 |
| 数据身份 | Tokenizer SHA-256 | 防止同大小但编码规则不同的词表被误认为一致。 |

## 4. 模块职责与实现顺序

以下名称来自本地已通过的 17 项模块导入检查；105723 快照中的中间模块编号不同，职责对应一致。顺序为建议的学习与实现顺序。

| 模块 | 职责与关键接口 |
| --- | --- |
| [data00_config.py](../../Step02_data/data00_config.py) | `DataConfig`，定义数据准备配置。 |
| [data01_preparation.py](../../Step02_data/data01_preparation.py) | `encode_documents`、`encode_split_documents`，批量编码并保留文档与划分标签。 |
| [data02_binary_writer.py](../../Step02_data/data02_binary_writer.py) | `TokenBinWriter`，写 Token Bin、Offsets、Metadata。 |
| [data03_indexed_corpus.py](../../Step02_data/data03_indexed_corpus.py) | `IndexedTokenCorpus`，读取文档及其切片。 |
| [data04_index_builder.py](../../Step02_data/data04_index_builder.py) | `build_document_index`、`build_sample_index`、`build_shuffle_index`、`build_and_save_indices`；每次构建一轮固定文档索引。 |
| [data05_get_dataset.py](../../Step02_data/data05_get_dataset.py) | `GPTDataset`，根据索引构建 X/Y。 |
| [data06_data_loader.py](../../Step02_data/data06_data_loader.py) | `build_dataloader`、`InfiniteCyclicBatchSampler`、`build_cyclic_dataloader`。 |
| [data07_prepare_dataset.py](../../Step02_data/data07_prepare_dataset.py) | `prepare_dataset`，提前检查配置，组织 Corpus、Tokenizer、存储与索引构建，发布数据版本。 |
| [data08_parallel_encoding.py](../../Step02_data/data08_parallel_encoding.py) | 按文件并行编码、分片缓存校验及有序合并；复用 Step00 的并行与缓存工具。 |

### 4.1 最小使用示例

以下例子直接读取本次已生成的数据，不重新准备语料；示例按通过验收的接口整理，未另行运行。

```python
from pathlib import Path
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import build_cyclic_dataloader

root = Path('outputs/verification/step02/v002')
corpus = IndexedTokenCorpus(root / 'train')
dataset = GPTDataset(corpus, root / 'indices', 128)
loader = build_cyclic_dataloader(dataset, batch_size=4, num_workers=0)
x, y = next(iter(loader))
print(x.shape, y.shape, x.dtype)
```

正式准备入口：`Workflows/Phase_A_Base_Pipeline/step02_data/workflow01_prepare_dataset.py`（源码快照中存在）；验收入口：`Workflows/Phase_A_Base_Pipeline/step02_data/workflow02_verify_data.py`（本地已运行通过）。

## 5. 测试与验证

### 5.1 Readiness Verification

运行环境：Windows x86_64，项目 `D:\01_cs336nanochat`，Python 3.12.13，uv 0.11.32，pytest 9.2.0，requests 2.34.2，PyArrow 26.0.1，regex 2026.11.19，tiktoken 0.14.0，NumPy 2.5.5，PyTorch 2.15.0+cu132。

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 2
```

| 检查 | 实际结果 |
| --- | --- |
| Environment Verification | 21/21 PASSED |
| Import Verification（Step00 4、Step01 5、Step02 8） | 17/17 PASSED |
| Readiness Verification | 38/38 PASSED |

初次执行发现 CLI 只支持 Step00/01；扩展 `check_environment.py` 的参数、依赖和导入列表后复验成功。未改动 Step02 核心实现。

### 5.2 Automated Tests

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step02_data.py -v
```

| 演进 | 实际结果 | 耗时 |
| --- | --- | --- |
| 基础版 | 6/6 passed | 1.47s |
| 扩展版（包含基础版） | 15/15 passed | 3.55s |

| 用例 | 验证目标 | 结果 |
| --- | --- | --- |
| test_binary_writer_and_indexed_corpus | 文件大小、Offsets、Memmap、文档切片 | PASS |
| test_three_indices | 三种索引与固定 Seed | PASS |
| test_dataset_next_token_prediction | X/Y、跨文档、长度及不匹配配置拒绝 | PASS |
| test_shuffled_dataset_and_memmap_restore | Shuffle 与序列化后恢复 Memmap | PASS |
| test_finite_dataloader | Batch 组装与 drop_last | PASS |
| test_infinite_cyclic_batch_sampler | 跨尾部采样、恢复位置、Torch RNG 隔离 | PASS |
| test_document_encoding | 模拟 Tokenizer、批量编码、BOS/EOS、空文档与标签 | PASS |
| test_token_dtype_boundary[uint16-65535-2] | uint16 最大合法 ID | PASS |
| test_token_dtype_boundary[uint32-4294967295-4] | uint32 最大合法 ID | PASS |
| test_writer_invalid_token_cleanup | 非法 ID 拒绝及不完整文件清理 | PASS |
| test_sample_length_boundary | T 与 T+1 Token 边界 | PASS |
| test_multiprocess_dataloader | 两 Worker 与单进程输出一致 | PASS |
| test_prepare_dataset_and_tokenizer_identity | 本地文本、真实 Tokenizer、划分及指纹 | PASS |
| test_dataset_version_immutability | 拒绝重复版本、构建新版本、旧文件不变 | PASS |
| test_insufficient_split_and_success_marker | 训练/验证数据不足及发布机制 | PASS |

测试使用人工 Token IDs、模拟 Tokenizer 或临时目录中的小型真实 Tokenizer 与文本，不依赖网络。14 个测试函数中，一个参数化函数产生两个用例，因此共 15 项。

### 5.3 Functional Verification

使用真实 WikiText-2 语料及 Step01 已验收的 Tokenizer 验证端到端数据流水线，不进入模型计算。

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step02_data.workflow02_verify_data --version 2
```

| 配置 | 实际值 |
| --- | --- |
| Dataset | WikiText-2 Raw（wikitext-2-raw-v1） |
| Source | https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet |
| Cache | datasets/verification/step00/downloads/train/6da3845b7f07e939/train-00000-of-00001.parquet |
| Seed / val_ratio | 42 / 0.1 |
| Train / Val Limit | 1000 / 100 |
| Tokenizer | outputs/verification/step01/tokenizer.json |
| Vocab Size | 1024 |
| Context Length / Batch Size | 128 / 4 |
| Device | CPU |
| Validation Workers | 0 / 2（对比前 3 个 Batch） |
| Output | outputs/verification/step02/v002 |

Tokenizer SHA-256：

```text
cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e
```

| 统计 | Train | Validation | 总计 |
| --- | ---: | ---: | ---: |
| Documents | 1000 | 100 | 1100 |
| Tokens（含 BOS） | 183024 | 18809 | 201833 |
| Samples | 1429 | 146 | 1575 |
| 跨文档 Samples | 647 | 64 | 711 |
| Token Bin bytes | 366048 | 37618 | 403666 |
| Storage dtype | uint16 | uint16 | — |

跨文档比例为 Train 45.28%、Val 43.84%。Token 文件大小均等于 Token 数量乘以 2 字节；上表不包含 Offsets、Metadata 或索引文件。Train/Val 的 Token 数比例不必等于配置的文档划分比例。Sample 数量符合 `floor((N-1)/128)`。

### 5.4 真实语料验收明细

| 检查项 | 结果 |
| --- | --- |
| Step01 verified tokenizer identity | PASS |
| Requested train and validation documents are available | PASS |
| No identical text shared across selected train and validation documents | PASS |
| Dataset publication marker exists | PASS |
| train: document and token counts; metadata identity | PASS |
| train: binary sizes, offsets and memmap storage | PASS |
| train: every stored document matches ordinary encoding + BOS | PASS |
| train: three indices and sample count | PASS |
| train: all X/Y samples match reference token stream | PASS |
| val: document and token counts; metadata identity | PASS |
| val: binary sizes, offsets and memmap storage | PASS |
| val: every stored document matches ordinary encoding + BOS | PASS |
| val: three indices and sample count | PASS |
| val: all X/Y samples match reference token stream | PASS |
| Validation: single-process and two-worker batches agree | PASS |
| Training: cyclic batch wraps around dataset tail | PASS |
| Training: batch shape, dtype and next-token alignment | PASS |
| Step01 tokenizer file unchanged | PASS |

```text
Training batch: X=[4, 128], Y=[4, 128], dtype=torch.int64
Example X[:16]: [443, 121, 337, 319, 97, 295, 361, 954, 290, 842, 266, 295, 582, 452, 115, 264]
Example Y[:16]: [121, 337, 319, 97, 295, 361, 954, 290, 842, 266, 295, 582, 452, 115, 264, 557]
Checks: 18/18 passed
Elapsed: 2.13s
Functional Verification: PASSED
```

参考序列由逐篇普通编码加 BOS 构成；独立计算索引期望值，逐个比对全部 1575 个 X/Y 样本。Train/Val 所选文档无完全相同文本交集，不代表已证明不存在近重复文本或其他形式的数据泄漏。2.13 秒是本次完整验证耗时，不是大规模性能 Benchmark。

## 6. 产物与复验

```text
outputs/verification/
├── step01/tokenizer.json
└── step02/v002/
    ├── train.bin
    ├── train.offsets.bin
    ├── train.meta.json
    ├── val.bin
    ├── val.offsets.bin
    ├── val.meta.json
    ├── indices/
    │   ├── train_document_idx.npy
    │   ├── train_sample_idx.npy
    │   ├── train_shuffle_idx.npy
    │   ├── train_index_meta.json
    │   ├── val_document_idx.npy
    │   ├── val_sample_idx.npy
    │   ├── val_shuffle_idx.npy
    │   └── val_index_meta.json
    └── _SUCCESS
```

再次执行真实语料验证时选择尚不存在的新版本，例如 `--version 3`（若 v003 已存在则改用其他新版本）；不得覆盖 v002 或已验收的 Step01 Tokenizer。上面的产物树依据脚本与通过的运行日志整理，未直接检查用户本地文件系统。

## 7. 阶段性结论

| 验收层次 | 结果 |
| --- | --- |
| Readiness Verification | 38/38 PASSED |
| Automated Tests（最终扩展版） | 15/15 PASSED |
| Functional Verification | 18/18 PASSED |
| 合计（不重复计算基础测试） | 71/71 PASSED |

Step02 在当前阶段验收范围内完成。归档 Commit：`14ad741`。保留已验收核心实现、测试文件与 v002 数据产物。尚未验证大规模数据吞吐、峰值内存占用、分布式采样、多 GPU 行为、严格断点续训及训练 Loss；这些不阻止进入 Step03，按对应后续阶段验证。

下一阶段：Step03 — GPT Model Architecture。先扩展 Readiness Check 支持 `--step 3`（本次通过日志仅证明支持 0/1/2），然后使用人工 Token IDs 验证模型组件与 Forward，再结合本阶段真实 Batch 进行集成验证，不在 Step03 验收中执行正式训练。


## 7. 2026-11-29 — Stage02 Minimal Refactor Candidate

本节记录基于 `LLM_From_Scratch_to_Chat_20261129_145306.zip` 的 Stage02 重构候选；补丁已在交付容器完成可运行测试，但仍须在用户 MacBook 应用并按本节验收后，才能记录为正式冻结。历史 2026-11-25 验收记录保持不变。

### 7.1 设计决策

- `DataConfig.num_workers` / `num_threads` 改名为 `encoding_workers` / `encoding_threads`，明确它们控制编码而不是 PyTorch DataLoader。
- 删除仅被测试引用、没有生产调用者的 `encode_document()`；编码接口不再暴露当前训练数据流程未使用的 EOS 参数。实际数据仍逐文档添加 BOS。
- 删除 Document Index 的 `num_epochs` 参数。生产数据准备固定构建一轮文档索引；训练多轮由 `InfiniteCyclicBatchSampler` 消费固定 Dataset 完成。
- `IndexedTokenCorpus` 在打开 Memmap 前检查 Token / Offsets 文件字节数，并验证 Offsets 从 0 开始、以 `num_tokens` 结束且严格递增；空 Token 文件也必须存在且大小正确。
- `build_dataloader()` 删除没有生产调用者的 `DistributedSampler` / rank / world_size 分支，继续调用 PyTorch DataLoader；有限与循环 DataLoader 均使用独立 `torch.Generator`。
- `prepare_dataset()` 在解析来源、加载 Tokenizer 和创建输出目录前检查数值配置；请求并行编码但不满足显式 Train/Val 文件及无限额条件时直接报错，不静默回退串行。
- 删除 `data07_prepare_dataset.py` 中未使用的默认常量和模块执行入口；Workflow 是操作入口。
- 保留 TokenBinWriter、NumPy Memmap、Document / Sample / Shuffle Index、GPTDataset、Spawn Worker 路径重开、InfiniteCyclicBatchSampler 和并行分片缓存/有序合并。

### 7.2 受影响调用者

同步更新 `workflow05_prepare_experiment_data.py`、`workflow09_benchmark_data_preparation.py` 和 Stage02 对应测试中的 DataConfig 字段名。性能测试不再构造多轮 Document Index，改为覆盖一轮索引的确定性和 Shuffle 行为。

### 7.3 容器侧候选验证

环境：Python 3.13.5、NumPy 2.3.5、PyTorch 2.10.0+cpu、pytest 9.0.2；未安装项目锁定环境中的 `tiktoken` 与 `pyarrow`。

- `compileall`：PASS。
- Stage02 / DP sampler / 向量化 Index / 并行数据准备专项：43 passed、6 skipped。
- 6 项跳过原因：3 项真实 Tokenizer 集成缺 `tiktoken`，2 项并行编码/失败路径缺 `tiktoken`，1 项真实 Parquet 集成缺 `pyarrow`。
- 多进程 DataLoader 输出一致及有限 DataLoader RNG 隔离测试通过；出现 4 条 Python fork 多线程 DeprecationWarning，未将 Warning 视为失败。
- Phase C 全量测试：17 passed、3 skipped。
- 完整 Phase A/B/C 联合测试在收集阶段因缺少 `tiktoken` 出现 3 个导入错误；Phase B 全量测试在 120 秒限制内未完成。未将其标记为通过。
- 未运行 MacOS Spawn 专项、真实 tiktoken/Parquet 编码、正式语料或 CUDA/DDP/NCCL 验收。

### 7.4 状态

`STAGE02_PATCH_CANDIDATE_READY_MACOS_ACCEPTANCE_PENDING`。本节记录补丁候选和容器测试，不代表已应用到 MacBook、已完成 Git Commit、已生成新的正式 Snapshot 或已完成全量验收。
