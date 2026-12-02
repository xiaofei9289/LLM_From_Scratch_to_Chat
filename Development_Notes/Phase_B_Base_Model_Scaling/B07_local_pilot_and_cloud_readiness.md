# B07-A / Cloud Readiness — 实施与验收手册

> 2026-11-29 Minimal 维护说明：以下正文保留历史设计、命令和验收事实；旧 HTTP 下载、自定义 hf:// 输入、use_manifest 已废弃，当前操作以 [Stage00 Minimal](../Phase_A_Base_Pipeline/Stage00_HF_Download_Policy.md) 为准。历史结果不代表新版本复验。

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **当前状态（2026-11-27）：** EXP001 B08 正式训练、产物收集及最终模型独立备份完成；B09 自动化评价及证据备份完成，人工 G3 质量验收待完成（`B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`）；EXP002/003 未单独放行；正式 SFT 未授权。 历史段落及旧待办仅为当时快照，以本文件末尾最新记录为准。

> 历史 B07-A.3 冻结基准：`LLM_From_Scratch_to_Chat_20261126_230626.zip`。B07-A.3 落地 Commit `64da3e9` 仍有效；B07-B All-in-One 落地提交 Commit ID `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；附带打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（含合并后笔记与证据目录；SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。（历史记录）
> 当前正式运行发布基准：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`；EXP001 B08 正式训练、产物收集及最终模型独立备份完成；B09 自动化评价及证据备份完成，人工 G3 质量验收待完成（`B09_AUTOMATED_COMPLETE_HUMAN_GATE_PENDING`）；EXP002/003 未单独放行；正式 SFT 未授权。
> 历史记录保留为当时快照；最新状态以文末“2026-11-27 — EXP001 正式预训练与 B09 自动化评价完成（最新状态）”为准，旧待办和硬件计划不再是当前执行要求。

## 1. 目的与因果关系
```mermaid
flowchart TD
    A[Experiment YAML] --> B[Resolve Sources + SHA256]
    B --> C[Audit exact document overlap]
    C --> D[Train BPE on train only]
    D --> E[Prepare Dataset with model context length]
    E --> F[Prepared config + statistics + manifest]
    F --> G[Training process: pause + save]
    G --> H[New process: strict resume]
    H --> I[Checkpoint + tokenizer snapshot]
    I --> J[Inference]
    F --> K[Cloud Readiness]
    K --> L[Cloud Pilot and config freeze]
```

仍调用现有 SourceConfig / resolve_sources / labeled_documents / train_tokenizer / prepare_dataset / run_experiment / InferenceEngine。不创建新的 BPE、Trainer、Dataset 或 Inference 实现。

## 2. B07-A.1 环境及回归（已验收）

2026-11-26 用户在 Ubuntu 22.04.5、2 × RTX 2080 Ti（每卡 21.66 GiB，SM 7.5）、Python 3.12.13、uv 0.13.10、PyTorch 2.15.0+cu132 环境实际运行。依赖声明与锁文件已同步回 162254.zip；不需要再次应用历史补丁或重新添加相同依赖。

```bash
cd /workspace/LLM_From_Scratch_to_Chat
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv pip check
set -o pipefail
bash verify_cloud_environment.sh --full 2>&1 | tee cloud_full_verification.txt
```

以上是复验命令，仅在环境或源码变化后按需执行，保存原日志后再覆盖同名文件。本轮证据见 [云端原始日志](../../cloud_full_verification.txt)。

| 验收项 | 实测结果 |
|---|---|
| 默认环境诊断 | 24 PASS / 0 FAIL / 3 SKIP |
| 项目环境及模块导入 | 22/22 + 40/40 = 62/62 |
| Local Pilot 专项 | 16/16 |
| GPU 可见全量 pytest | 212 passed / 2 skipped / 2 warnings |
| CPU/GPU DeviceMesh、Gloo/NCCL | 通过 |
| 双卡 FP32 DDP / optimizer / bucket view / resume | 通过 |
| 完整脚本 | 29 PASS / 0 FAIL / 2 SKIP |

Windows 的 GBK 读取问题可用 `PYTHONUTF8=1` 临时绕过；torchrun/libuv 问题仍未修复。本次 Linux 替代验收不代表 Windows 全量通过。RTX 2080 Ti 不支持原生 BF16，两个 CUDA pytest 跳过（native CUDA BF16 required）；正式 GPU 上必须补验。fork 与 broadcast_buffers 警告已记录，不直接变更同步语义。GPU resume 专项不是四卡独立 torchrun 重启验收。

## 3. B07-A.2 配置真实小语料（已验收；保留复验说明）
建议复用 Phase A 的 WikiText-2 小语料，固定具体 revision/文件并记录真实来源。实际使用固定 WikiText-2 revision（见第 4 节验收结果），已通过 HF 网络下载与离线路径复用。不要下载大型正式语料来做 tiny Pilot。

在当前云端项目根目录复制配置：

```bash
mkdir -p outputs
cp -n Experiment_Settings/pretraining_configures/local_pilot_tiny.yaml outputs/local_pilot.yaml
```

保留原 tiny YAML，编辑副本。填写 `preparation.source.train_source` 和独立 `val_source`，支持 TXT/JSONL/Parquet，路径相对项目工作目录或绝对路径。没有独立 val_source 时使用现有确定性 hash split。验证集必须有足够 Token 构造 context_length 的样本。用几十至几百篇小文档即可，实际数量与词表/样本构造有关。

```yaml
preparation:
  source:
    train_source: datasets/raw/pilot_train.jsonl
    val_source: datasets/raw/pilot_val.jsonl
    use_manifest: false
  tokenizer:
    max_chars: 100000
    doc_cap: 2000
  train_limit: 1000
  val_limit: 200
  benchmark_sources: []
```
`model.vocab_size` 为 Tokenizer 唯一目标词表；`model.context_length` 为 Dataset 唯一 context 来源。tiny 配置 280 vocab（含 15 merge）、32 context、64 hidden、2 layers、FP32 CPU，不是正式实验。如果语料不足以达到目标词表大小，停止并调整真实小语料或 tiny 配置；不自动缩小正式模型。

## 4. 一键 Pilot（Linux 云端单设备，已通过）

先运行 CPU Pilot，验收通过后再运行单卡 FP32 Pilot；两个任务必须使用新准备目录与 Run ID（如以下标识已存在，改用新的标识）。不要使用 torchrun，也不要使用双卡或 BF16 tiny 配置。

```bash
set -o pipefail
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow06_local_pilot --config outputs/local_pilot.yaml --prepared-dir outputs/prepared/local_pilot_v001 --run-id pilot_001 --steps 4 --pause-step 2 --device cpu 2>&1 | tee outputs/local_pilot_cpu.log
```

CPU 通过并核对产物后：

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow06_local_pilot --config outputs/local_pilot.yaml --prepared-dir outputs/prepared/local_pilot_gpu_v001 --run-id pilot_gpu_001 --steps 4 --pause-step 2 --device cuda 2>&1 | tee outputs/local_pilot_gpu.log
```

上述命令为手动复验示例，不是本次实际执行路径；实际采用项目根目录 `run_real_corpus_local_pilot.sh`（下方记录）。
`prepared-dir` 与 `run-id` 必须是新目录/标识。workflow06 先调用 workflow05，再以两个独立 Python 进程分别训练到暂停步和严格恢复到最终步，最后使用现有 InferenceEngine 加载 Run 的词表快照，最多生成 8 token。该短训练仅验证功能，不要求生成有意义文本。连续训练与恢复权重/优化器一致性另由专项测试比较。

产物：
```
outputs/prepared/local_pilot_v001/
  source_manifest.json
  corpus_audit.json
  dataset_stats.json
  tokenizer.json
  dataset/ (_SUCCESS, bin, offsets, indices)
  prepared_experiment.yaml
  _SUCCESS
outputs/experiments/local_pilot_tiny/pilot_001/
  resolved_config.yaml
  experiment_manifest.json
  tokenizer.json
  checkpoints/ (training_metrics.csv, checkpoint_step_*.pt)
  local_pilot_result.json
```
应检查：准备目录完成标记、字典大小、context、train/val 样本、SHA；manifest sessions 顺序 paused/completed、最终 step=4、推理加载成功；日志按 step 记录 train/eval/summary，暂停和恢复各有独立 summary。不可变数据目录和 run 不能并发写。失败的准备目录保留作诊断，不覆盖重跑。

CPU 与 GPU 两次的准备目录、实验目录、日志均建议归档；不以短训练的生成质量或 CPU/GPU 位级一致作为本阶段条件。两次已通过，Development Log 与 Pending Verification 本批同步更新。

### 4.1 实测验收记录

- 源码基准：`162254.zip` + 用户确认已覆盖 B07-A.1 四份文档；新增执行脚本 `run_real_corpus_local_pilot.sh`（云端项目根目录）。未提供新源码 ZIP 或 Git commit，不将文档覆盖视作源码重验。
- 原始证据：`real_corpus_local_pilot.log`（建议保存于项目根目录），SHA256 `dd42d6f509848bf5fb2442d11fd32f38b83c3fd206639310c606b1549ca9b6b2`；上传的 `(1).log` 与原日志逐字节一致，仅为同一次实验。实验目录 `/root/rivermind-data/llm_local_pilot/b07a2_20261126T083337Z_wOshCw`。
- 实际命令：`bash run_real_corpus_local_pilot.sh`（可通过 `set -o pipefail; bash run_real_corpus_local_pilot.sh 2>&1 | tee real_corpus_local_pilot.log` 复验）；脚本复用现有 workflow06/05/04 及 Step00–05，未安装依赖或修改训练算法。CPU 在线，单卡 CUDA FP32 离线复用；独立准备目录、Run ID `pilot_cpu`/`pilot_gpu`。
- 原始语料：`hf://datasets/Salesforce/wikitext@b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet`；6,357,543 bytes；文件 SHA256 `e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7`。确定性文档 hash split，seed 42、val_ratio 0.1，train_limit 1000、val_limit 200。脚本断言精确全文 train/val overlap=0；不等同完整污染审计。文档上限导致最终比例不必等于 90:10。
- 模型：91,968 参数，vocab 280、context 32、DP=1、FP32、compile=False，micro batch 2、accumulation 2；128 tokens/step，4 steps（512 训练 Token 位置/次）。

| 实测项 | CPU | 单卡 CUDA |
|---|---:|---:|
| Train 文档 / Token / 样本 | 1000 / 392590 / 12268 | 相同 |
| Val 文档 / Token / 样本 | 200 / 78027 / 2438 | 相同 |
| Train / Val 可用 Token | 392576 / 78016 | 相同 |
| Step 1–4 Training Loss | 5.6434 / 5.6625 / 5.6142 / 5.6395 | 显示精度相同 |
| Step 2 Val Loss / PPL | 5.6350 / 280.0582 | 5.6350 / 280.0584 |
| Step 4 Val Loss / PPL | 5.6310 / 278.9459 | 5.6310 / 278.9462 |
| 暂停/恢复/最终 checkpoint | Step 2 / Start Step 2 / Step 4 | 相同 |
| 推理 | `The history offfffffff` | 相同 |

- Tokenizer SHA256 `ead8596fbf5637cbe4a0b7c4601cebf2e127e0dafbeafffd376bad21bdc04bc2`；Dataset SHA256 `179e73e1562185a6d2c28969c29d74677a18bf15b57def11906fa1efabfdd598`（包含 validation）。CPU/GPU source identity、统计及两种指纹相同。脚本检查准备/数据 `_SUCCESS`、非空样本、固定 HF URL、manifest completed、sessions paused/completed、step2/4 checkpoint 文件存在、tokenizer snapshot 及推理结果；最终两次 PASS，GPU `HF_HUB_OFFLINE=1` 路径复用成功。
- 结论：B07-A.2 功能验收通过。日志与脚本核对，不是直接审阅云端二进制或重跑。短训练生成无意义、PPL 接近词表大小正常；不证明模型质量、CPU/GPU 位级等价、正式规模吞吐或四卡 BF16。GPU 离线路径成功不意味着独立冷缓存下载或正式规模缓存可靠性已验收。
- 风险：HF 报过去 30 天 egress 较高，可能限速/阻断；本次下载成功。正式数据先核验版本/文件/许可/容量，分批下载；数据盘释放实例不保留，先归档脚本、日志、配置、manifest、审计及关键 checkpoint（按需）。
- 下一任务：B07-A.3.1 Corpus Selection，复核 B03 三组候选来源及历史参考映射；正式语料清单、BPE 字符预算、Token 预算仍未冻结。随后分批下载、划分与审计、正式 BPE/Dataset、Cloud Readiness、四卡 B07-B；B08 仍 No-Go。

## 5. B07-A.3 正式数据准备（历史实施说明；最新见文末）

[B03 Corpus Selection](B03_corpus_selection.md) 三组候选已确定，不用 WikiText-2 作正式语料。首批8文件下载验收及 MiniMind 四组审计通过，FineWeb 初审重合待清理；完整流程见本节末尾最新实施方案。历史参考精确对应和许可仍需核验；不在此阶段冻结正式训练 Token 数。
以下为历史手动 Workflow 示例；当前改用本节末尾 All-in-One 入口自动生成候选配置，不修改原 YAML。EXP001 原始 target_tokens 仍为空，依据实际 usable_train_tokens 生成候选预算，不直接冻结。
```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data --config Experiment_Settings/pretraining_configures/exp002_nanochat_185m.yaml --prepared-dir outputs/prepared/exp002_v001
```
- `source_manifest.json` 固定读取文件列表、路径、字节数、SHA256；HF 网络 URL 必须在正式前固定 40 位 commit 的 `/resolve/<sha>/`；新增显式 `hf://` 路径使用同一固定 commit 的可选 Hub SDK，保留原 HTTP 下载。
- `corpus_audit.json` 使用 SQLite 磁盘哈希表统计实际读取/限制范围内的文档、字符、UTF-8 字节、同 split 重复及跨 split 精确全文重合。训练/验证或训练/benchmark 全文重合直接拒绝。空值和空文档已经由现有 Reader 过滤，不能从此统计推断原始缺失比例。无近似/子串重复检查，不等于完整污染检测。
- `benchmark_sources` 填真实独立评估文本，使用相同 reader 文本字段。正式评估集及文本协议需另行冻结；不能把占位 benchmark 文档作为最终证据。近似重复或长文中含评估题时，可按风险调用现成去重工具并做针对性评估。
- 实际数据统计包括原始编码 token、样本数、可用训练 token（sample_count × context_length）。Effective Epochs = planned_tokens / usable_train_tokens，解释循环采样重用次数，不代表独立文档轮次，也不等于准确的唯一 token 数。
- 大规模 SHA、SQLite 审计及 Python BPE 消耗需测量；准备前后原始文件各扫描一次，且会校验生成数据。不要使用 20 亿字符默认值盲目训练 BPE。

### Hugging Face 数据下载（可选）

原本的本地文件、普通 HTTP/HTTPS 下载保持不变。显式 `hf://datasets/<组织>/<仓库>@<40位commit SHA>/<文件路径>` 才走 `huggingface_hub.hf_hub_download`。`train_source`、`val_source` 和 `benchmark_sources` 均可使用；多个 shard 用有序 YAML 列表，不自动下载整个仓库。固定 commit，不允许 `main` 或 branch；不同仓库/revision 各自缓存，保留扩展名。文件实际字节数与 SHA256 仍由 workflow05 记录。

EXP001 的候选示例（历史版本文件已核对存在，**非冻结正式语料**；仍需指定 tokenizer.max_chars 和确认预算）：

```yaml
preparation:
  source:
    train_source: "hf://datasets/jingyaogong/minimind_dataset@f66c92ca277fe7a71a217a1d1e8d43a84684f934/pretrain_hq.jsonl"
    val_source: null
    use_manifest: false
```

来源：[固定 revision 文件页](https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/f66c92ca277fe7a71a217a1d1e8d43a84684f934/pretrain_hq.jsonl)；网页公布 SHA256 为 `82b19375460d44feb15937ea3712121b5292271cf18eb87407b6d3e27427c18b`，实际下载后再核对。此示例不会修改正式 YAML 或自动启动下载。

依赖为可选；普通 HTTP/本地数据不需要 Hub SDK。当前 162254 已声明 `hf` extra（huggingface-hub==1.16.1）、`dev` group（pytest==9.2.0），并同步 `uv.lock`（64 packages）。Linux 已实测通过安装、版本和锁文件检查；新节点按需同步：

```bash
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv pip check
```

之后使用 `uv run --no-sync ...`，或 `uv run --locked --extra hf ...`。不要求所有训练节点都安装下载 SDK；只在使用 HF URI 的准备节点安装。WikiText-2 真实 Hub 下载及离线路径复用已验收；正式首批8文件下载校验通过，完整244文件下载、缓存吞吐仍待验证。若需要更换 SDK 版本，应先锁定并复验。

最新预算日志：项目盘可用 19.49 GiB、`/root/rivermind-data` 可用 196.26 GiB、56 logical CPU、MemTotal 263977672 kB。用户已明确 RAM/磁盘按需扩容，不作为设计约束；正式训练计划4 × RTX 6000（型号未确认）。本次 tiny Pilot 已实际使用数据盘独立目录，正式大型数据/缓存/Checkpoint 应按实际容量放到数据盘并备份。释放实例可能丢失数据盘内容，不把镜像当作数据盘备份。

### Dataset 向量化优化

- Sample Index：直接从 offsets 取得文档长度，`np.cumsum` 计算全局文档边界，`np.searchsorted(side="right")` 批量找到边界；每 100 万个样本边界分块，控制额外临时数组。Document/Shuffle Index 的 RNG 与语义不变。
- Dataset：Memmap 文档切片 → `np.concatenate(..., dtype=np.int64)` → `torch.from_numpy` → X/Y。只保留文档切片列表，不再创建逐 token 的 Python int；生成的新数组可写且独立于原 Memmap，Tensor 共享该数组内存。跨文档、最后一个 token、uint16/uint32、样本长度及顺序保持一致。
- 无数据格式变更，无需重建既有不可变 Dataset；新数据仍使用独立版本目录。实际 IO、GPU 利用率和训练吞吐待 B07-B 验收；Python BPE 和每 Step 指标同步暂不修改。

### 5.1–5.3 最新实测验收（2026-11-26）

- 远端元数据：`check_formal_corpus_budget.sh`，244文件、22.791 GiB；MiniMind 固定 revision `f66c92ca277fe7a71a217a1d1e8d43a84684f934`，FineWeb `4c8f30d6756da75362432a4d5569e1b229263b71`。EXP002 80、EXP003 240 个 Train 分片，Val 01822、Calibration 01820、Test 01821。
- `download_formal_corpus.sh first`：8/8 size/SHA256 通过，共2.128 GiB，清单 `/root/rivermind-data/llm_experiments/reports/raw_corpus_first_verified.json`。HF egress 警告未阻断本次下载，剩余236片仍待下载。
- `audit_first_corpus.sh`：MiniMind Train 1,398,764文档、569,218,403字符、1,585,207,644 UTF-8 bytes，内部重复816保留，Val/Calibration/Test 去重后7254/3558/3523；四组跨集合精确全文重合0。FineWeb 4个 Train 分片共212,992文档，与 Val/Calibration/Test 重合110/100/99，评估集间29/32/30（按 Val-Cal、Val-Test、Cal-Test），仅初步审计。完整数值见 [Development Log](../Development_Log.md)。
- 产物：`/root/rivermind-data/llm_experiments/corpus_audits/first_20261126T090901706157Z`；已通过的初审不替代 All-in-One 完整清理。保留源及日志。未开始正式 BPE/训练。

### 5.4–5.6 All-in-One 正式数据准备（历史交付说明；最新状态见文末，不直接重启 v001）

交付 `B07_Formal_Data_Preparation_All_In_One.zip`，适用 162254 基准。新增 workflow08 / shell 入口 / README，替换 workflow05 增加 `existing_tokenizer` 可选路径，附原下载脚本。未确认用户已合并；如自行修改过 workflow05，先比较差异。默认不修改核心 Step、依赖和原候选 YAML。

```bash
cd /workspace/LLM_From_Scratch_to_Chat
unzip -o B07_Formal_Data_Preparation_All_In_One.zip
set -o pipefail
bash run_formal_data_preparation.sh 2>&1 | tee formal_data_preparation.log
```

- 默认 `formal_v001`，复用已校验下载；重新生成正式审计目录。EXP001 先完成，随后下载全部 FineWeb（240 Train + 3 Eval），扫描全部240片后从评估集剔除 Train 重合；评估集按 Validation→Calibration→Test 优先级精确去重。两组英文实验共享清理评估文本、独立 BPE 与 Dataset。
- Train-only 确定性抽样，MiniMind 5M/10M 字符（6400 vocab），FineWeb 各自10M/20M（65536 vocab）。完整词表且 roundtrip 通过者按固定 Calibration 样本 bytes/token 最大选择，平局取较小预算；记录耗时、RSS、词表与指纹，Test 不用于筛选。失败不自动缩减词表。
- 复用已选 Tokenizer 直接构建完整 Dataset；EXP001 候选 `2 × usable_train_tokens`，EXP002/003 保留 3,711,959,040 / 11,219,763,200 目标 tokens。静态 `workflow07.check_plan` 不等于正式硬件验收；保存每组 `*_accepted.json`，全部通过生成 `final_summary.json` 与 `tokenizers_and_reports.zip`。
- 默认目录 `/root/rivermind-data/llm_experiments/formal_preparation/formal_v001/`；每组 `prepared/` 含 tokenizer.json、dataset、source_manifest、corpus_audit、dataset_stats、prepared_experiment.yaml、_SUCCESS。重复执行同策略同 run-id 复核已完成阶段；未完成 BPE 或半成品 Dataset 重新构建。可单独 `--only-minimind`；如扩大字符预算使用新 `--run-id`，参见包内 README。
- 本地交付只做语法/编译及模拟测试，缺 tiktoken/PyArrow，真实集成和修改后回归待验。建议先复验 `Test/test_phase_B/test_phaseb09_local_pilot.py`，再做必要全量回归；避免把修改前的212 passed 当作新 Workflow 的结果。
- 备份轻量 Tokenizer/report ZIP 及完整 prepared、对应原始/划分文本、评估文件、manifest；绝对路径迁移后须重绑并校验，现有 check_plan 会复核 source_manifest 的源文件身份。轻量 ZIP 本身不够直接训练。释放实例之前保存必要数据。
- 最终仍须独立核验语料许可、近似/子串污染、评估协议、正式 B07-B 四卡正确性及性能，不能自动开启 B08。

## 6. Cloud Readiness
B07-A.2 已通过；待正式数据、预算与独立评估文本准备后执行（目前未执行）：
```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow07_check_cloud_readiness --config outputs/prepared/exp002_v001/prepared_experiment.yaml --world-size 4 --plan-only
```
无 GPU 可以做上述 plan-only；会检查来源文件、数据指纹、词表/上下文、精确审计、计划 token、有效轮数及 checkpoint 磁盘估算。磁盘粗估按参数数 × 12 字节 × 峰值文件数，不保证实际磁盘足够（序列化元数据、数据、临时文件及缓存另需空间）。

云端去掉 `--plan-only`，如计划开启 compile 加 `--require-compile`。调用既有环境验证入口、CUDA / NCCL / GPU 数量 / BF16 / Triton 能力检查。该步骤不能证明真实通信可用，也不代替四卡测试。迁移机器路径变化时应在新环境生成准备配置或按实际绝对路径重新验证身份，不直接使用 Windows 绝对路径。

## 7. B07-B 云端实测和正式 Go/No-Go
按 Pending_Verification C01–C13 在正式四卡硬件执行（双卡 FP32 只作为预验证证据）：四卡 FP32/BF16 DDP、Strict Resume、实际推理、FlashAttention/GQA/compile、通信精度、I/O、显存和吞吐，三组实际模型规模及真实语料。不要只验证微型模型。实测后冻结 GPU、batch、tokens、warmup、预算、参考权重、评估协议、代码 commit。失败或未验收不得运行 `--confirm-formal`。该开关是人为确认，不自动替代验收证据。

## 8. 后续非本批实现
- B07-B 性能分析：profile 每步 loss 同步、Python BPE、已向量化的 Dataset/Index Builder 真实 IO；有证据再考虑 Rust BPE 或进一步重构。
- B09：统一同一原始评估文本、BPB / Log-Likelihood 评分与 lm-evaluation-harness 适配，预训练前先冻结评估协议。不同 tokenizer 的 PPL 不直接横向比较。
- Phase C/D：Chat Template、Assistant Loss Mask、有效监督 Token 加权、通用 stop_token_ids、多轮对话状态与上下文；共享现有训练/推理系统。
- FSDP/ZeRO/TP/PP、高级推理调度继续暂缓；不自研优化器或通信算子。

### DP01–DP05 候选实现说明（2026-11-26）
以 203925 为基准，CLI 并行参数默认仍为 1/1/8/1，`--resume-shards` 默认关闭。审计缓存保留全文哈希，重算 eval 交集，SQLite 全局统计语义保持一致；编码缓存绑定词表 SHA256，按原顺序合并 bin 和 offsets 后全局建索引。缓存位于新 run 的稳定目录，失败分片不发布，已完成分片复用；抽样/BPE 和最终合并/索引仍非内部断点恢复。所有新参数纳入 policy，旧 run ID 不兼容。仅在独立代码副本及新 run ID 中验收，正式 v001 不变。Benchmark 使用固定已验收词表及同一子集，逐字节比较并报告耗时、吞吐、父进程及子进程最大 RSS（不是进程树总峰值）。详细命令见 README_DP_P0_P1.md。当前真实 Parquet/tiktoken 测试和正式加速比仍待确认。


## 2026-11-26 — 云端验收与续跑决策（历史快照，已由文末 DP05 结果更新）

### 正式数据准备暂停快照（用户报告）

运行目录：`/root/rivermind-data/llm_experiments/formal_preparation/formal_v001`。原串行版本已停止（`PAUSED_AFTER_EXP002`，进程/tmux 已停）；云端已同步 P0/P1 代码。

| 项目 | 状态 |
|---|---|
| ModelScope 补齐 | FineWeb 243/243 PASS（新下56、复用187；此前用户报告） |
| Raw Corpus | 244/244 PASS，约22.8 GiB |
| FineWeb split | 240/240扫描完成；清理报告及身份仍需复核 |
| EXP001 | accepted，约351M train tokens；6400 vocab，选10M chars，B/token约4.528；候选 max_steps10705 / warmup535 / 约702M计划 tokens |
| EXP002 | accepted，约4.24B train tokens，prepared 约8.2G，65536 vocab |
| EXP003 | 未完成；仅空/半截 `EXP003_lfuayo_u`，不作为验收产物 |
| final_summary.json | 未生成 |
| 数据盘 | 约36G/197G；释放实例不保留数据盘，镜像亦不包含数据盘 |

已报告 accepted 不等同本次独立验证 marker、Dataset SHA256、源文件和评估集身份。保留两个正式产物及旧 policy；最终核对 ModelScope 来源与固定 HF SHA256 清单、评估集清理证据和训练预算。实际可用 CPU/RAM 需用 nproc/free/lscpu 重查（欢迎界面24核/116GB与历史56逻辑核/约252GiB不一致）。

### 云端验收证据（2026-11-26 UTC 13:22:52）

- 命令：`UV_DEFAULT_INDEX=https://pypi.org/simple uv run --no-sync python verify_dp_p0_p1.py 2>&1 | tee verify_dp_p0_p1_cloud.log`。
- 首次报告 `20261126T131908408702Z` 在 lock_check 失败：清华默认索引与 uv.lock 中官方 PyPI 来源不一致；临时覆盖环境变量后 64 packages lock check 通过。保留原锁文件，不重新 lock，也不永久改变镜像配置。
- 环境：Linux，Python 3.12.13，pytest 9.2.0，NumPy 2.5.5，PyTorch 2.15.0+cu132，tiktoken 0.14.0，PyArrow 26.0.1。
- 专项：9 passed / 0 failed / 0 skipped，6.92s；全量：221 passed / 2 skipped / 2 warnings，110.68s（223 项）。此前 212 passed / 2 skipped / 2 warnings；新增9项通过，不把专项与全量相加。
- 两项 skip 均为 `test_phaseb04_mixed_precision.py` 的 native CUDA BF16 required（RTX 2080 Ti 环境）；两条 warning 均为 Phase A `test_multiprocess_dataloader` 的多线程进程 fork DeprecationWarning。正式 GPU BF16 仍待验，fork 警告保留跟踪。
- 报告目录 `/workspace/LLM_From_Scratch_to_Chat/outputs/verification/dp_p0_p1/20261126T132252874154Z/`，含 `dp_tests.xml`、`full_regression.xml`、`verification.log`、`summary.json`；建议归档原文件。用户贴出的终端日志为本次证据，未直接读取远端报告或重跑。
- 终端明确 `Performance benchmark NOT run; no speedup claim.`。不能把正确性通过等同性能通过、正式240片规模验收或跨版本迁移通过。

### DP01–DP06 状态

| ID | 最新状态 | 证据或未完成事项 |
|---|---|---|
| DP01 · P0 | 测试范围内通过 | 审计串并行等价、真实 Parquet、评估集变化、抽样顺序、Worker 失败 |
| DP02 · P0 | 测试范围内通过 | 真实 tiktoken 与 Parquet 编码；正式 EXP003 未跑 |
| DP03 · P0 | 测试范围内通过 | bin/offset/meta 有序合并及空分片、真实编码对照 |
| DP04 · P1 | 测试范围内通过 | 审计及编码缓存复用、失效、Worker 异常不发布成功标记；正式长任务重启待验 |
| DP05 · P1 | 待性能实测 | Workflow09 已同步，未运行真实语料 Benchmark；不声明加速倍数 |
| DP06 · P2 | 未实施 | 自研 BPE 核心不改，按实测决定 |

### 下一步与跨版本边界

1. 用 `nproc`、`free -h`、`lscpu`、`df -h /root/rivermind-data` 核实资源。使用 EXP002 accepted marker 定位 prepared config 与已冻结 tokenizer，固定8个 FineWeb 训练分片，独立数据盘输出运行 Workflow09，初选 1x8、4x4、7x4、7x8；逐字节与串行比较，记录 audit/dataset 时间、吞吐、资源统计及加速倍数。必要时32片扩展测试14/28 workers。RSS 指标按 benchmark 实际口径（非完整进程树峰值）解释。
2. 根据实测选择 Worker/Thread 参数，保留 PyArrow 线程与 I/O 余量。无需重复已通过的全量 pytest，除非代码或环境变更。
3. **Workflow10 尚未实现、未交付、未同步、未测试**。拟新增 `Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`，不是 Workflow09 的依赖。
4. 实现并测试跨版本继承：核对旧 policy、EXP001/002 markers、prepared、Tokenizer/Dataset 指纹、raw 与清理后的 heldout 及扫描证据；保留旧 run 不变，使用新 run-id（候选 formal_v002），记录来源及配置。只有证据完整才复用旧 split；缺失则重新验证或扫描。新旧 workflow08 policy/schema/源码指纹不同，不能直接用新版重启 formal_v001，不删除/修改旧 policy 规避保护。新 run 默认也不会自动继承已有实验。
5. 仅准备未完成 EXP003（并行模式），保留其旧半成品但不信任为完成产物；三组统一静态计划、指纹及产物验收，生成 final_summary 和归档。数据迁移需完整 prepared、源与 heldout、证据及路径重绑；轻量 reports ZIP 不含完整数据。
6. 冻结合并后的源码及证据，再进行 B07-B 正式硬件验收和 B08。GPU 具体型号、最终配置、BF16、跨 torchrun 恢复与 NCCL 尚未验收。正式训练目前 No-Go。

## 2026-11-26 — DP05 实测验收与 Workflow10 接续（历史快照，已由文末最终验收更新）

### 当前决策与证据边界

- 最新证据归档：`cloud_sync_from_gpuhome_20261126_214043.zip`，CRC 检查通过；建议将其原目录 `Verification_Evidence/B07_A3_formal_v001_20261126/from_cloud/` 原样归档入项目。归档包含日志、marker、报告、配置与正式 tokenizer，不包含完整 raw、clean heldout 文本或 Dataset 二进制文件。此次未连接云端、未重跑 benchmark/pytest；实际远端文件仍须在迁移前校验。
- 原串行 `formal_v001` 已在 EXP002 accepted 后暂停（`pause_after_exp002.log`: `PAUSED_AFTER_EXP002 2026-11-26T13:13:26Z`）。保留旧 run、旧 policy 与两个正式产物；`EXP003_lfuayo_u` 半成品不得当作完成产物。未见 EXP003 accepted 或 final_summary，B07-A.3 尚未关闭。
- DP01–04：云端 9/9 专项、全量 221 passed / 2 skipped / 2 warnings；真实 tiktoken、Parquet、失败传播、缓存复用与有序合并已通过测试范围内的验收。DP05：8 train shards + clean val 实测与指纹验收已完成。DP06 自研 BPE 优化未实施，不是当前阻塞项。
- 推荐结束本轮 CPU 并行性能探索，采用 `audit_workers=7, encoding_workers=7, encoding_threads=8, sampling_workers=8, resume_shards=True` 作为 EXP003 的候选运行参数（不是模型 YAML 参数）。7×8 为本轮四组中最快；sampling_workers=8 未单独跑性能对照，审计规模与正式240片不同。32片扩展测试可选，不作前置门槛；没有证据证明全局最优或正式全量任务必然获得同样加速。
- 下一项开发任务：`Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`，尚未实现、交付、同步或测试。新 run 候选 `formal_v002`；旧 policy 不修改、不删除，不直接用新源码恢复旧 run。完整迁移验收后只处理 EXP003；不得无验证复制 accepted marker。保留跨版本 provenance，最终统一校验三组数据、静态训练计划和产物并生成 final_summary。正式 GPU 验收与训练仍 No-Go。

### 正式语料与已验收产物（归档报告级核验）

Raw manifest `reports/raw_corpus_exp003_verified.json`：UTC 12:14:26，244文件，24,471,528,657 bytes（约22.791 GiB）。ModelScope 补齐日志保留，原始固定来源身份仍需迁移时实际复验。

| 指标 | EXP001 | EXP002 |
|---|---:|---:|
| 模型参数 | 104,030,976 | 184,830,720 |
| Vocab | 6,400 | 65,536 |
| 选中 BPE 字符预算 | 10,000,000 | 20,000,000 |
| 候选 BPE 耗时(s) | 223.003 | 19.753 |
| Calibration B/token | 4.528151 | 4.870639 |
| Train documents | 1,398,764 | 4,269,056 |
| Train tokens | 350,781,894 | 4,244,519,648 |
| Usable train tokens | 350,781,440 | 4,244,518,912 |
| Val documents | 7,254 | 47,700 |
| Val tokens | 1,809,181 | 47,470,115 |
| Planned tokens | 701,562,880 | 3,711,959,040 |
| Max steps | 10,705 | 7,080 |
| Warmup steps | 535 | 354 |
| Effective epochs | 2.0 | 0.87453 |

两组 `*_accepted.json` 各引用7份证据，已逐份核对归档 bytes+SHA256，14/14 匹配；两份 `prepared/tokenizer.json` 的 SHA256 与 marker stats 匹配。`formal_training_frozen` 均为 false。候选训练预算不是最终 GPU 训练配置。EXP001 目录 `EXP001_eix_di_l/prepared`，EXP002 `EXP002_4r1qb1d0/prepared`。完整 Dataset、原始语料及清理后的文本未归档，不能直接在本地据此复算实际 Dataset 指纹。EXP003 仍待正式 BPE 与建库，不能默认复用 EXP002 tokenizer（独立实验）。

| ID | Dataset SHA256（marker） | Tokenizer SHA256（已复算） |
|---|---|---|
| EXP001 | `830566ea3b97f5f555644735c93e3f1e044336d1f01bed4d74558277f9c1a1a3` | `f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3` |
| EXP002 | `83b47e9592fbb0c568ccec621658ff422029c25d1e8f5b2b56d64ac69af738b6` | `5090cdd4326839d478ad854c0d0eab802cc05a13d7ba03ac3bda1717f2edeb2f` |

FineWeb `fineweb_split_zsd7fnpd/split_report.json`：扫描240个 Train 分片，Validation→Calibration→Test 优先级精确去重，Train 保留。清理记录：

| Split | 原始 | Train overlap removed | Eval duplicate removed | Retained |
|---|---:|---:|---:|---:|
| validation | 53,248 | 5,540 | 8 | 47,700 |
| calibration | 53,248 | 5,401 | 34 | 47,813 |
| test | 53,248 | 5,569 | 64 | 47,615 |
| 合计 | 159,744 | 16,510 | 106 | 143,128 |

共移除16,616篇（10.40%），unique_train_eval_matches=16,480；重复出现次数不等于唯一哈希数。清理范围为精确全文哈希，未验证近似重复、语义重复或子串污染。EXP002 审计报告 train 内重复81,905篇（保留），train-val/train-benchmark/val-benchmark 精确交集均0。实际 clean 文件需依照 split report 中的 bytes/SHA256 在云端复验，不仅检查目录存在。

### DP05 实测：真实 FineWeb 8 分片

证据：`benchmarks/dp_8shards_20261126_132657/` 下 `data_preparation_benchmark.csv`、`data_preparation_benchmark.json` 和 `profile_0.json`–`profile_3.json`（均位于上述归档的 `from_cloud/root/rivermind-data/llm_experiments/` 下）。固定 EXP002 65,536 词表 tokenizer，8个训练 Parquet + 1个清理后的 validation 文件；审计同时绑定 calibration/test。Train 427,008 documents / 424,368,521 tokens；Val 47,700 / 47,470,115；合计 474,708 documents / 471,838,636 tokens。BPE Training 不计入 benchmark。

| Profile | Audit (s) | Encoding (s) | Merge (s) | Index (s) | Dataset (s) | Audit+Dataset (s) | Dataset tokens/s | 整体 Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1×8 | 33.846 | 223.643 | 0.000 | 0.063 | 224.178 | 258.024 | 2,104,750 | 1.000× |
| 4×4 | 15.047 | 89.840 | 1.014 | 0.049 | 91.455 | 106.502 | 5,159,246 | 2.423× |
| 7×4 | 12.368 | 62.674 | 1.103 | 0.057 | 64.466 | 76.834 | 7,319,212 | 3.358× |
| 7×8 | 12.122 | 49.029 | 1.242 | 0.080 | 50.934 | 63.056 | 9,263,795 | 4.092× |

- 最快已测 7×8：Audit 2.79×、Encoding 4.56×、Dataset 4.40×、Audit+Dataset 4.09×；合计耗时 258.024s → 63.056s（减少75.56%）。Dataset 吞吐 2.105M → 9.264M tokens/s（包括 train+val，CPU 数据处理，非模型训练吞吐）。Ordered Merge 1.242s，Index 0.080s，非当前主要瓶颈。
- 四份 profile 的输入记录、15个产物文件 SHA256（bin、offsets、meta、indices、_SUCCESS）、dataset 与 audit 哈希记录完全一致。Dataset SHA256 `033fe8b4d38604c47a4ed839c09033ee3773a13a5e427b695faff21f386672b6`；Audit SHA256 `b7597a1b52580241120a1474adc99b14d5c652b27ee5add7d5fc8bb7488594bf`。这是归档哈希记录一致性及云端 benchmark 的逐字节比较结果，不是本次重新读取所有 bin 文件计算哈希。
- 机器实测：2× Intel Xeon E5-2680 v4 @2.40GHz，28物理核 / 56逻辑 CPU，2 NUMA nodes，251 GiB RAM / 230 GiB available，数据盘197G、36G已用、161G可用（benchmark 前）。CPU cgroup 配额未验证，56逻辑核不等于56物理核。资源字段以报告实际定义为准，父进程 RSS / 子进程最大 RSS 不是同时刻进程树峰值；不声称已测 CPU 饱和度。7×8 父峰值640,659,456 bytes、子峰值634,621,952 bytes（报告字段）。

### DP05 完成时实施操作边界（历史快照）

已执行的 benchmark 命令（供复现，当前不必重跑）：

```bash
cd /workspace/LLM_From_Scratch_to_Chat
RUN=/root/rivermind-data/llm_experiments/formal_preparation/formal_v001
CONFIG=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["prepared_config"])' "$RUN/EXP002_accepted.json")
TOKENIZER="$(dirname "$CONFIG")/tokenizer.json"
BENCH=/root/rivermind-data/llm_experiments/benchmarks/dp_8shards_$(date -u +%Y%m%d_%H%M%S)
mkdir -p "$(dirname "$BENCH")"
set -o pipefail
uv run --no-sync python -u -m Workflows.Phase_B_Base_Model_Scaling.workflow09_benchmark_data_preparation \
  --config "$CONFIG" --tokenizer "$TOKENIZER" --output-dir "$BENCH" \
  --max-train-shards 8 --profiles 1x8 4x4 7x4 7x8 2>&1 | tee "${BENCH}.log"
```

本次仅更新笔记，Workflow10 的 CLI 尚未设计完成；不提供假定已可执行的迁移命令。先实现并测试迁移，再用新的 run-id 续跑；不要直接重启 formal_v001，不删除任何旧产物。完整数据及评估文本仍在云端，必须保留可访问路径并验证真实文件。

### DP05 完成时验收清单（历史快照）

- [x] DP01–DP04：9项云端专项通过，221项回归通过（2项原生 BF16 skip 保留待正式 GPU 验收）。
- [x] DP05：8片真实语料四组性能对照及串并行哈希一致性通过；7×8 为已测最快，作为候选。
- [ ] 可选：32片扩展性、多次重复、随机化执行顺序及 I/O 缓存/NUMA/CPU 配额控制；不阻塞 EXP003。
- [ ] DP06：BPE 性能优化按证据决定，暂不实施。
- [ ] M01：实现 Workflow10，验证旧 policy 与源版本、accepted schema、证据文件、实际 Dataset/Tokenizer 指纹、raw manifest 及清理后的 heldout 身份；失败关闭，不绕过验证。
- [ ] M02：迁移测试覆盖损坏/缺失 marker、源/评估文本/Tokenizer/索引改变、旧 run 不变、已完成实验跳过、重复运行及失败不发布 final_summary；明确哪些证据不足需重扫，不能仅凭归档路径声称可复用。
- [ ] M03：新 run formal_v002 记录继承关系、源路径及策略；只生成 EXP003 独立 tokenizer 与 Dataset，分片缓存实际恢复验收；不修改或重建已接受的 EXP001/002。
- [ ] M04：三组最终完整验收、静态 plan、final_summary、完整数据备份及源码冻结；释放实例前确认数据备份（数据盘不随镜像保存，释放实例丢失）。
- [ ] B07-B / B08：正式 GPU 选型、真实规模 FP32/BF16、四卡或最终确定的 DP 规模、跨 torchrun resume、NCCL、吞吐、显存与评估协议；未通过不正式训练。

## 2026-11-26 — B07-A.3 三组正式数据统一验收（历史快照，归档结果见文末）

### 1. 最终验收结论与证据边界

- 2026-11-26 UTC 14:46（北京时间/新加坡时间 22:46，日本时间 23:46），用户贴出的真实云端终端日志显示 `PASS: all three accepted; no GPT training.`，并返回 Bash 提示符。B07-A.3 执行及三组统一数据验收通过；归档、源码冻结和目标 GPU 迁移仍未完成。不是 B08 正式训练成功。
- 原 `formal_v001` UTC 13:13:26 在 EXP002 后安全暂停；P0/P1 优化、DP05 性能测试之后，使用 Workflow10 创建 `formal_v002`，验证并引用 EXP001/002 的旧产物及完整 FineWeb Split，仅准备 EXP003。旧目录不改、不删；旧半成品 `EXP003_lfuayo_u` 不作为验收产物。
- 新增交付 `B07_Workflow10_Resume_Formal_Preparation.zip`：`Workflows/Phase_B_Base_Model_Scaling/workflow10_resume_formal_preparation.py`、`Test/test_phase_B/test_phaseb12_formal_resume.py`、`README_Workflow10.md`。不新增依赖，不替换已验收的 Workflow05/08/09，不改变模型 YAML 或训练核心。当前合并版本以文首组合基准记录，尚无最新完整源码包或 commit 可复核。
- 此次更新依据用户贴出的 Workflow10 测试、只读验收、实际续跑及最终 PASS 日志，并沿用上一轮已读取的 `cloud_sync_from_gpuhome_20261126_214043.zip` 证据（该归档止于 v001/DP05）。尚未取得 v002 最终 JSON、报告 ZIP、全部数据文件或最新合并源码；本次不连接服务器、不独立复算远端 SHA256、不重跑测试。最终 PASS 是实际云端日志证据，不是本地报告内容已验收或 GPU 已可正式训练的证明。

### 2. Workflow10 云端测试与真实迁移

| 项目 | 实际结果 |
|---|---|
| Workflow10 专项 | 8 passed，0 failed，0 skipped；7.75s |
| 全量回归 | 229 passed，0 failed，2 skipped，2 warnings；101.57s（231项） |
| 与 P0/P1 版本比较 | 221 → 229 passed；原两项 skip、两项 warning 保持；专项8项已包含于全量，不重复累计 |
| 原生 CUDA BF16 | 两项 skip：test_phaseb04_mixed_precision.py:141/150；2080 Ti 不支持原生 BF16，目标 GPU 补验 |
| DataLoader fork | 原 Phase A test_multiprocess_dataloader 两条 DeprecationWarning；保留跟踪，不归因于 Workflow10 |
| `--check-only` | 244 raw 文件 SHA256、EXP001/002 实际产物、split 身份校验通过；未启动建库 |
| 正式续跑 | `[RESUME] prepare EXP003 only; reuse verified FineWeb split`；无重复准备 EXP001/002，无重复执行完整污染扫描 |
| 统一验收 | 最后一次 raw 244/244 SHA256、EXP001/002/003 `[VERIFIED]`、最终 PASS；final_summary 路径已打印 |

专项8项覆盖：只读检查/重复执行，旧信任锚变化、raw 变化、heldout 变化、Dataset fingerprint 损坏、新 policy 不符、失败不发布 summary、继承 marker 变化。真实长任务中断再恢复未在本轮执行，不把专项测试等同正式长任务重启验收。

实际执行命令（历史证据，已完成，不必重跑）：

```bash
cd /workspace/LLM_From_Scratch_to_Chat
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb12_formal_resume.py -v -ra
uv run --no-sync python -m pytest Test -q -ra
set -o pipefail
uv run --no-sync python -u -m Workflows.Phase_B_Base_Model_Scaling.workflow10_resume_formal_preparation \
  --run-id formal_v002 --check-only 2>&1 | tee workflow10_check_only.log
# 在 tmux formal_resume 中执行：
uv run --no-sync python -u -m Workflows.Phase_B_Base_Model_Scaling.workflow10_resume_formal_preparation \
  --run-id formal_v002 2>&1 | tee -a formal_v002_resume.log
```

### 3. EXP003 正式规模实测与三组数据汇总

- UTC 14:08 创建 `formal_v002/EXP003_sfq4owl0`；14:11 已报告240/240抽样完成、首个10M字符 BPE 候选 vocab=65536、B/token=4.8437、10.80s；最终入选候选和20M试验详情待读取 `tokenizer_trials.json`，不能从第一候选推断最终选中结果。
- UTC 14:40 241/241 编码文件 ready（240 train shards + 1 clean validation），建库完成；UTC 14:46 全局 PASS。自创建 EXP003 工作目录至建库约32分钟，至全局验收约38分钟（分钟级终端时间，不是精确分阶段计时；包含最终验证，不包含此前只读检查和初次迁移校验）。
- Workflow10 默认参数 audit_workers=7、encoding_workers=7、encoding_threads=8、sampling_workers=8、resume_shards=True；本次命令未覆盖这些默认值。7×8 是8片 benchmark 已测最快，未证明全局最优。正式240片没有同规模串行对照，不能宣称全量4.09×，不由38分钟反推 encoding-only 吞吐。
- DP05 实测仍以此前8片 + clean val、471,838,636 tokens 为准：Audit+Dataset 258.024→63.056s，4.092×，减少75.56%；Encoding 223.643→49.029s，4.56×；15个文件哈希一致。DP06 BPE 核心优化暂缓，32片扩展测试可选。

| 指标 | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| 参数量 | 104,030,976 | 184,830,720 | 560,712,960 |
| Vocab | 6,400 | 65,536 | 65,536 |
| Context | 512 | 2,048 | 2,048 |
| Train docs | 1,398,764 | 4,269,056 | 12,789,760 |
| Train tokens | 350,781,894 | 4,244,519,648 | 12,731,199,336 |
| Usable train tokens | 350,781,440 | 4,244,518,912 | 12,731,197,440 |
| Val docs | 7,254 | 47,700 | 47,700 |
| Val tokens | 1,809,181 | 47,470,115 | 47,460,676 |
| Global batch（候选） | 128 | 256 | 256 |
| Tokens/step | 65,536 | 524,288 | 524,288 |
| Target / planned tokens | 701,562,880 | 3,711,959,040 | 11,219,763,200 |
| Max steps | 10,705 | 7,080 | 21,400 |
| Warmup steps | 535 | 354 | 1,070 |
| Effective epochs（约） | 2.000 | 0.875 | 0.881281 |
| 数据准备 | 串行 | 串行 | 并行 7×8 |
| 最终统一验收 | PASS | PASS | PASS |

实际 train tokens 合计 17,326,500,878（含共享原始文本、独立词表编码，非全局去重规模）；候选累计训练预算 15,633,285,120 tokens。EXP001 预算为可用语料约两遍，EXP002/003 为约20 tokens/parameter 的既定候选预算，均不要求恰好一遍。训练预算尚未冻结；参考模型训练量/许可及严格对标仍需核对。数据准备 PASS 不代表已训练或已达到模型质量目标。

EXP003 日志中的 tokenizer SHA256：`3f7839f3aaf9b793bb59419db918fe73ffdef1bdab0cdf642905f1d8eb3e0a83`。Dataset SHA256、最终 tokenizer 候选、各 split audit 详细值待读取最终报告，不编造。候选静态计划 checkpoint 峰值估算 26,914,222,080 bytes（约25.07 GiB），检查时可用磁盘 120,749,404,160 bytes（约112.46 GiB），`disk_estimate_ok=True`；不代表最终训练节点磁盘/显存已通过。污染检测范围为 reader-filtered 文档的精确 UTF-8 全文哈希，不含近似重复、子串或语义检测。

### 4. 当时归档与迁移门槛（历史快照）

正式运行根目录 `/root/rivermind-data/llm_experiments/formal_preparation/`。`formal_v001` 内实际保留 EXP001 `EXP001_eix_di_l/prepared`、EXP002 `EXP002_4r1qb1d0/prepared`、MiniMind split、`fineweb_split_zsd7fnpd`；`formal_v002` 内 EXP003 `EXP003_sfq4owl0/prepared`、继承 markers、policy、migration_report、shard_cache、final_summary 和轻量 reports ZIP。Workflow10 `finish()` 源码先发布 migration_report、轻量 ZIP，再发布 final_summary；最终日志证明成功分支已返回，但仍须实际检查文件及归档 CRC/内容。

```bash
BASE=/root/rivermind-data/llm_experiments
RUN=$BASE/formal_preparation/formal_v002
ls -lh "$RUN"/*accepted.json "$RUN"/policy.json \
  "$RUN"/migration_report.json "$RUN"/final_summary.json "$RUN"/tokenizers_and_reports.zip
cat "$RUN/final_summary.json"
unzip -t "$RUN/tokenizers_and_reports.zip"
du -sh "$BASE"/* "$BASE"/formal_preparation/formal_v001 "$RUN"
df -h /root/rivermind-data
```

- 归档证据：完整 `formal_v002_resume.log`、`workflow10_check_only.log`、专项与全量测试原始日志（若未持久化则保留用户贴出的记录）、三份 accepted、policy、migration_report、final_summary、tokenizers_and_reports.zip、三组 tokenizer/trials/input/prepared YAML/stats/audit/source_manifest、split_report、raw manifest、既有 DP05 四组 profile 与 CSV/JSON。核对 marker 引用证据的 bytes/SHA256，复核 EXP003 新 Dataset 指纹及选中候选；归档不等于完整数据备份。
- 备份或迁移完整三套 `prepared/dataset`（bin、offsets、meta、全局 indices、_SUCCESS）及 tokenizer、配置、必要 raw 和全部 clean heldout/mini split、旧新 policy 和来源证据；优先保留目录关系与原始证据。旧 `formal_v001` 是新 run 的真实数据依赖，不可仅备份 v002；轻量 `tokenizers_and_reports.zip` 不含大型 Dataset、raw 或 clean 文本。
- 若目标路径变更，保留原始报告与身份，制定明确的路径重绑与 provenance 方案，不能直接篡改旧 policy/marker/sha 或复制后假定通过；在新服务器用现有 Workflow07 等核验实际来源、Tokenizer、Dataset、模型词表/Context 与预算。Workflow10 的历史绝对路径及信任锚约束不是自动跨机器迁移工具。
- 最新合并完整源码 ZIP/commit、证据归档及备份可恢复性确认后再冻结当前源码/数据基准。不要释放当前实例直到备份及迁移可用性验证通过；云平台明确 `/root/rivermind-data` 不随镜像保存，释放实例数据丢失。Shard cache/benchmark 临时目录是否清理需另行核查依赖并确认备份，不盲目删除。

### 5. 下一阶段 B07-B / B08：未开始

先确定正式 GPU（此前讨论 RTX PRO 6000 Blackwell 96GB ×4、A800 80GB ×2/×4；具体型号、数量与价格未冻结）。在目标节点完成环境/驱动/NCCL/拓扑、数据迁移、真实模型 FP32 对照、BF16 原生正确性、SDPA/GQA 实际后端、Micro Batch/显存、DDP 扩展、必要的 compile/通信/优化器对照、独立 torchrun 恢复及真实规模短 Pilot。记录吞吐、显存峰值、数值误差、估算总训练时间及费用，再确定 global batch/accumulation、训练预算、LR/评估/Checkpoint 策略。正式四卡或经确认的替代 DP 规模必须实际验收；不把候选 GPU 性能估算当跑分，不把当前 2080 Ti 的测试替代目标环境。B08 仍 No-Go，Phase C/D/E 未开始。

### 当时验收清单（历史快照，已由文末更新）

- [x] B07-A.1/A.2 环境、真实小语料 Pilot。
- [x] D01–D09 执行层：244 raw、完整 split、三组正式 Tokenizer/Dataset 及实际云端校验（最终报告细节待归档）。
- [x] DP01–DP04 专项正确性（9/9），DP05 真实8片性能及一致性（4.09×），正式 EXP003 应用成功。
- [x] M01 Workflow10 实现与交付；M02 云端专项8/8、全量229 PASS/2 SKIP；M03 真实旧产物校验与继承、只准备 EXP003。
- [x] M04 执行层：三组全局验收 PASS，final_summary 路径已报告（2026-11-26 UTC14:46）。
- [ ] M04 归档层：实际读取 final_summary、migration_report、EXP003 marker/trials、轻量 ZIP 并核对证据与哈希；收集完整日志。
- [ ] 完整源码/数据基准冻结、外部备份、恢复验证、目标节点路径重绑及复验；旧 run 仍需保留。
- [ ] DP04 正式长任务实际中断/恢复专项（可选工程研究）；DP05 32片扩展/重复实验（可选）；DP06 BPE 优化暂缓，均不阻塞当前归档。
- [ ] 许可及参考模型版本/训练预算准确对照；近似污染评估如需要另做，不扩大已有验收声明。
- [ ] B07-B 目标 GPU 全部必要门槛及计划启用的优化通过；2个 native BF16 skip 补验；独立 torchrun 严格恢复/NCCL/真实模型资源与吞吐。
- [ ] B08 正式配置、预算及质量评估协议确认并冻结后才启动 GPT 预训练。

## 2026-11-26 — B07-A.3 证据审查、源码冻结与 B07-B.0（最新）

### 1. 当前唯一基准与证据边界

- 冻结源码：`LLM_From_Scratch_to_Chat_20261126_230626.zip`，5,081,521 bytes，385 ZIP 条目（293 文件），CRC PASS；SHA256 `1107c7794b94809333e6d8daf38e579947bc8ef066b6ab027786da5f49f5f7a4`。取代 203925 + P0/P1 + Workflow10 等分散补丁，不重复应用旧补丁。前次源码审查：126 个 Python AST 通过，P0/P1、Workflow10、专项测试、两个验收脚本、四份笔记均与交付一致，原模型、训练、推理和锁文件未改变。落地 Commit ID `64da3e9` 已记录；源码冻结不等于训练配置冻结。
- 最终证据：`B07_A3_final_evidence_20261126T145820Z.zip`，4,414,230 bytes，70 个文件，CRC PASS；SHA256 `b02025cf424ba1fdebc97996dc1ddac3e0bc277b70440cd5cfca288793356ae4`。已从云端下载并上传审查。建议独立保留原 ZIP，或放入 `Verification_Evidence/B07_A3_Final_Acceptance/`；230626 ZIP 未内嵌原始 Evidence ZIP（已有部分报告），无需为此改变冻结源码。若需 Git 跟踪，注意 `.gitignore` 的 `*.zip`。不要将完整 Dataset 放入源码 ZIP。
- 实际云端 `collect_b07_final_evidence.py` 报告三组 Dataset SHA256 与 tokenizer 均通过，归档 PASS。此次笔记更新重新读取两个 ZIP 并复核内部证据；未重跑 pytest，未读取未上传的大型 bin/raw 文件。229 passed、2 native BF16 skipped、2 既有 fork warnings 来自用户终端日志；Workflow10 8/8 同样来自实际日志。DP 专项9/9、221 回归有归档 XML；不将不同轮次测试相加。
- Final Summary 与三份 v002 Accepted 内容完全相等；v001/v002 EXP001/002 marker 逐字节相同；21 项引用证据与三个正式 tokenizer SHA256、5 项迁移锚点均匹配；内部 `tokenizers_and_reports.zip` CRC PASS；迁移清单中 52 个实际归档文件复算 bytes/SHA256 均一致。244 raw 的实际内容验收依据云端记录，非本次本地读取。
- 前次 Policy 对照 97 项记录中96项匹配；唯一缺失 `Workflows/Phase_B_Base_Model_Scaling/._workflow10_resume_formal_preparation.py` 为 macOS AppleDouble 元数据，不是真实源码。历史 policy 保持原样，不恢复元数据；未来新 policy 过滤 `._*`，旧 Workflow10 严格重跑可能因此拒绝。已完成产物不受影响，不要求重建数据。

### 2. 最终 Tokenizer、Dataset 与污染检测细节

| 实验 | 最终 BPE 字符数 | BPE 耗时(s) | Calibration bytes/token | Train 内重复 | Dataset SHA256 |
|---|---:|---:|---:|---:|---|
| EXP001 | 10,000,000 | 223.003 | 4.528151 | 816 | `830566ea3b97f5f555644735c93e3f1e044336d1f01bed4d74558277f9c1a1a3` |
| EXP002 | 20,000,000 | 19.753 | 4.870639 | 81,905 | `83b47e9592fbb0c568ccec621658ff422029c25d1e8f5b2b56d64ac69af738b6` |
| EXP003 | 20,000,000 | 19.272 | 4.870190 | 700,856 | `f3ec0f2dd43da9e134350179fa52b0e7135e90259a425adb2c07f11d3220197f` |

EXP003 的 10M 候选为 10.803s、4.843726 bytes/token；20M 候选为 19.272s、4.870190 bytes/token，精确 vocab=65536、round-trip 通过，依据校准压缩率选20M。三组 train/val、train/benchmark、val/benchmark 精确全文重合均为0，val/benchmark 内部重复均为0；训练内部重复按既定策略保留。不外推为近似/语义/子串零污染。原三组 token、step 与预算表继续有效，`formal_training_frozen=false`。

### 3. 迁移清单与实际备份边界

清单 `migration_inventory.json` 在最终 Evidence ZIP 根目录，`source_root=/root/rivermind-data/llm_experiments`，333个不同相对路径，共62,157,003,149 bytes（57.89 GiB）。清单不是备份；raw/split 哈希继承已验收报告并检查大小，Dataset/Tokenizer 重新计算哈希。目标端必须实际逐文件重算哈希。

| 类别 | 文件数 | Bytes | GiB（约） |
|---|---:|---:|---:|
| raw | 244 | 24,471,528,657 | 22.7909 |
| dataset | 42 | 35,360,023,685 | 32.9316 |
| split | 7 | 2,313,553,078 | 2.1547 |
| tokenizer | 3 | 8,637,105 | 0.0080 |
| report | 26 | 2,911,509 | 0.0027 |
| accepted | 5 | 349,115 | 0.0003 |
| marker | 6 | 0 | 0.0000 |

同时保留原始 Evidence ZIP 和冻结源码 ZIP（不属于333个数据文件的容量统计）。`formal_v002` 引用 `formal_v001` 的 EXP001/002、split 及信任锚；必须保持相对目录结构及原始 JSON/YAML 内容。迁移清单不含失败尝试、Shard Cache、Benchmark 临时 Dataset；不因此自动删除源端任何数据。目标路径优先保持原路径；若不同，生成独立运行配置和重绑报告，不能就地修改历史报告/指纹。完整持久备份和恢复均未完成，禁止释放当前源实例。

### 4. B07-B.0 当前任务：正式数据备份、断点迁移和完整性验收

用户已确认优先实施此任务，本轮先更新笔记，尚未交付迁移代码。设计原则：独立 Workflow，复用现有指纹函数、标准库及成熟文件传输工具（候选 rsync/SSH），不自研网络协议，不改变核心 Dataset/Trainer，不重新编码。以最终 Evidence 内清单作为可信输入，固定清单哈希；目标端校验路径约束、文件数、总大小及逐文件 SHA256；复制时保留部分文件用于续传，完成校验才发布成功记录。支持重复执行、只读验证、损坏/缺失文件拒绝、断点恢复、目标容量预检；无自动删除源端和无校验覆盖。持久备份优先于 GPU 租用；建议预留至少70 GiB 备份空间（工程余量建议，不含训练 checkpoint）。

候选文件：`Workflows/Phase_B_Base_Model_Scaling/workflow11_migrate_formal_data.py`、`Test/test_phase_B/test_phaseb13_data_migration.py`；最终接口及实现待源码审查后决定。验收要求：合成样例验证中断/重复执行/损坏/缺失/越界路径拒绝；实际333项备份后逐项验证；目标服务器同样验收，验证 Dataset 指纹、Tokenizer、Prepared YAML 路径、读取真实 batch，形成独立迁移报告；任何失败均不得标记迁移 PASS。保留至少一份独立可恢复持久备份，目标节点恢复及验收完成后才考虑释放源实例。

### 5. B07-B 正式实施路线（候选，未实施）

| 阶段 | 工作 | 状态 |
|---|---|---|
| B07-B.0 | 数据备份、迁移及验收工具 | 当前，待实现/实测 |
| B07-B.1 | 230626 训练性能专项 Code Review | 待执行 |
| B07-B.2 | FP32 baseline、BF16 AMP、SDPA/Flash/GQA、优化器及 compile 组合验证 | 待执行 |
| B07-B.3 | Micro Batch/Accumulation/VRAM 调优 | 待执行 |
| B07-B.4 | 1/2/4卡 DDP strong/weak scaling、通信性能 | 待执行 |
| B07-B.5 | 真实 Dataset 短 Pilot、监控、独立 torchrun checkpoint resume 与推理 | 待执行 |
| B07-B.6 | 正式硬件、吞吐/显存、成本、训练与评估配置冻结 | 待执行 |
| B08/B09 | 正式预训练及 Base Model Evaluation | No-Go，依赖前置门槛 |

现有 2080 Ti 适合提前做基础功能测试，native CUDA BF16 两项仍需目标硬件补验。GPU 型号/数量未冻结；现有原生 DDP 优先，不先引入 FSDP/TP/PP、自定义 kernel。保留全 FP32 对照并明确 TF32 状态；训练性能收益以实际测量为准。三组候选训练预算不变。Phase C/D/E 未开始。

### 当前验收清单（唯一最新状态）

- [x] B07-A.1/A.2 环境与真实小语料 Pilot；B07-A.3 三组正式数据统一验收。
- [x] DP01–05 阶段验收、8片4.09×实测及一致性；Workflow10 云端实际续跑；229 PASS/2 SKIP。
- [x] M04 最终 Evidence 云端生成、本地同步及实际报告/归档核验；三组最终 tokenizer/数据指纹已记录。
- [x] 230626 完整源码基准冻结；落地 Commit ID `64da3e9`（`64da3e9907b4525fc76f6d4fea04dffe76c2cd73`），附带打包 `LLM_From_Scratch_to_Chat_20261126_232455.zip`；最终数据身份已确定，正式训练配置未冻结。
- [ ] B07-B.0 迁移工具实现及专项测试（包括中断恢复、损坏拒绝）。
- [ ] 333个文件实际持久备份、逐项大小/SHA256 校验及恢复验证；目标节点迁移、路径绑定、真实 batch 验收；不提前释放源实例。
- [ ] B07-B.1 性能专项审查及必要修复；B07-B.2–B07-B.6 目标 GPU/NCCL/BF16/性能/续训全部必要门槛通过。
- [ ] 许可、参考模型精确版本和训练预算对照、评估协议及正式配置冻结，B08 才 Go。
- [ ] 可选工程研究：DP04 正式长任务中断、DP05 32片复测、DP06 BPE 优化（暂缓）；不阻塞迁移。

## B07-B All-in-One — 当前候选实施（取代此前 B07-B.0–B.6 的独立开发里程碑）

基于 232455：统一 Workflow11 + 验收 YAML + 专项 Test，复用 Workflow01/02/03/04/07；迁移传输用 rsync，保留冻结清单及历史报告原字节。一次性交付，不新增核心训练模块，不要求重复正式数据准备。EXP003 优先有限性能组合，其他模型独立短程验收；实际显存、吞吐、续训、推理和预算/配置均需目标 GPU 实测。详见[当时的训练前验收说明](../History/Training_Readiness_20261127.md)。当前代码为待验收候选，尚未执行持久备份/目标迁移、GPU 验收与人工配置冻结；B08 仍 No-Go。旧阶段记录作为历史证据保留。正式训练预算和 Global Batch 不变；模型架构与数据身份不变。

合并入库记录：Commit `51400d2`（`51400d2a4e8305647fb3e68ba28d171a4f95093b`）；打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。代码已入库，不等于 GPU/迁移验收通过。

## Cleanup & Final Hardening（当前候选，待实际验收）

基于 `LLM_From_Scratch_to_Chat_20261127_000358.zip`，只调整 Workflow02/11、验收 YAML、专项测试及维护文档。历史脚本归档，重复日志仅在校验同字节副本后清理；原 Step00–05、正式预算、依赖锁及冻结证据不变。EXP003 最多两个候选延长复测；真实 Pilot 8 步、暂停 4 步，独立测量预热 2 步。当前仍须执行本地回归、独立备份、目标迁移与 GPU 验收，人工冻结后 B08 才 Go。此前分阶段路线及测试记录为历史，不代表本次验收结果。

本地落地（增量，未执行执行包一键清理）：已手工替换 `workflow02_benchmark_precision.py`、`workflow11_final_training_readiness.py`、`final_training_readiness.yaml`、`test_phaseb13_final_training_readiness.py` 为 Cleanup 加强版。未运行 `01_apply_cleanup.py`（无根目录删重/Archive 归档/整份笔记覆盖）；未改 `.gitignore`。保留既有入库记录：Commit `51400d2` / 记录提交 `82ab9f8` / 打包 `LLM_From_Scratch_to_Chat_20261127_000358.zip`（SHA256 `ab697059c6e39759d0ce94fc4729b7d55f18deccf447ca233abf773ef7553ddf`）。B08 仍 No-Go。


## 002240 MacBook 单源维护与 Cleanup（本轮实施范围）

MacBook 是唯一源码维护与发布端；Windows/Linux 同步同一 Git commit 或冻结源码 ZIP，独立建立环境。基于 `20261127_002240`，保留已经手工合入的 Workflow02/11、验收 YAML、25 项专项 Test，不重复旧补丁。根目录重复文件仅在原始 Evidence 同字节校验后删除；历史脚本、README、交付报告按 Archive/Verification_Evidence 归档。`.gitignore` 为 Workflow11 冻结 ZIP 设置例外，`.gitattributes` 保护历史证据字节。旧段落保留历史含义。源码更新不等于验收：本地全量回归、独立持久备份、目标迁移、GPU 集中验收、人工配置冻结均需实际执行，B08 仍 No-Go。

## 2026-11-27：Single-Experiment Readiness（最新决策，优先于旧记录）

- 用户报告 MacBook Cleanup/Repair 后 254 passed、0 failed、2 skipped，002240_repaired 发布成功；011502 内容审查与发布清单一致。本补丁尚需重新执行 MacBook 全量验收与发布。
- MacBook 唯一源码维护发布，Linux 云端唯一 GPU 验收训练端；Windows 不再是验收门槛。
- EXP001（104M）采用方案 A 系统级对比，保持自主模型、Tokenizer、Packing、Muon+AdamW、Global Batch 128、Seed 42、原候选预算。仅实测调整计算效率配置。
- 完整备份和迁移 333 项冻结数据。Workflow11 每次显式指定单一 EXP001/002/003，独立搜索、Pilot、Resume、候选配置及报告；取消 EXP003 优先搜索及三组统一放行。
- 先 EXP001 在 2×RTX 4090 48GB 候选环境验收、人工冻结配置、正式训练、质量和产物验收；用户确认通过才启动 EXP002，之后 EXP003。GPU 环境和改装显存稳定性待验证。
- `PASS_PENDING_MANUAL_FREEZE` 只覆盖当前 selected_experiment，非正式授权；`formal_training_authorized=false`。旧三组执行示例及 Windows 验收要求仅为历史。详见[当时的训练前验收说明](../History/Training_Readiness_20261127.md) 与本轮执行手册。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

用户报告：旧发布版本 MacBook 263 passed/2 skipped，Linux 265 passed；333 项数据（62157003149 bytes）SHA256 PASS，双 RTX4090 各28 GiB读写 PASS。普通 BF16 实际 Pilot 严格续训失败，四个普通性能组合均失败。独立连续训练也失败；启用确定性策略的带追踪诊断通过（详细见 [B06.14](B06_Training_System/B06_14_training_reproducibility.md)）。本轮将策略纳入源码，须新发布并复验。Workflow11 支持显式 GPU-only，成功仅 GPU_PASS_BACKUP_REQUIRED；独立备份仍是 B08 前提。固定 EXP001 micro batch=16 可避免重复全范围搜索。

## 2026-11-27 — B06.14 / EXP001 云端技术验收通过（历史快照：独立备份前）

- MacBook：`outputs/mac_b0614_20261127T051504Z_78273/local_report.json`；用户终端显示 `LOCAL PASS` 与 `SOURCE RELEASE PASS`，25 个替换、2 个新增文件已应用。新版 pytest 的精确通过/跳过数量尚未提供，不沿用旧版265项作为新版实测数量。
- 正式发布：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip` 及同名 `.release.json`；云端实际部署 `/root/rivermind-data/source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`，发布身份检查 PASS。完整发布 SHA256 和原始 ZIP/receipt 尚未提供本次独立复核；目录名中的哈希前缀不是完整哈希。
- 云端报告：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/readiness_report.json`；用户上传终端日志显示 `GPU_PASS_BACKUP_REQUIRED (B08 NO-GO)`、`strict_repeat=PASS`、`strict_resume=PASS`、`backup_verified=false`、`formal_training_authorized=false`。
- 候选配置：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/EXP001_formal_candidate.yaml`；报告记录 SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710`。候选文件本身尚未提供，正式冻结前须按实际文件及报告核对。

### 已验收配置（未人工冻结）

| 项目 | 已验收候选 / 计划约束 |
|---|---|
| 模型 | EXP001 MyModel-MiniMind，104,030,976 参数；方案 A 系统级对比 |
| 硬件 | 2× RTX 4090，驱动报告每卡49,140 MiB；SYS 跨 NUMA |
| 软件 | PyTorch 2.15.0+cu132，CUDA runtime 13.2 |
| 计算 | BF16 AMP + Native DDP + deterministic=true + compile_model |
| 显式优化 | 只选 compile_model；未选择 native_gqa、flash_attention、fused_adamw；自动 SDPA 后端仍可启用 |
| 批量 | 每卡 micro=16，DP=2，accumulation=4；Global Batch=128，context=512 |
| 训练计划 | seed42，Muon+AdamW，LR 3e-4，10705 steps，701562880 tokens；原预算不改 |
| 策略 | warn_only=false，CUBLAS_WORKSPACE_CONFIG=:4096:8，NVIDIA_TF32_OVERRIDE=0，cudnn.benchmark=false，matmul_precision=highest，cudnn.allow_tf32=false |

批量16是本轮固定候选，而非确定性模式下全范围 Micro Batch 搜索证明的全局最优。正式训练与恢复须保持已验收的运行时策略、候选配置、数据身份及并行拓扑一致。

### 实测与成本

| 指标 | 实际报告 |
|---|---:|
| 选中候选短程 Benchmark | 136716.6286944621 tokens/s |
| Benchmark step | 479.3564661871642 ms |
| Benchmark warmup / measurement | 5 / 10 steps |
| Benchmark loss | 6.5061354637146 |
| Peak allocated | 6645886464 bytes（约6.19 GiB） |
| Peak reserved | 7067402240 bytes（约6.58 GiB） |
| 真实语料稳定训练吞吐 | 144964.54275092555 tokens/s |
| Pilot validation loss | 8.572641372680664 |
| Pilot perplexity | 5285.071212558654 |
| 预计正式训练净时长 | 1.3443189215766596 h（约1小时21分钟） |
| 预计净训练费用 | 5.377275686306638 CNY（整机4元/h） |

估算公式：701562880 ÷ 144964.54275092555 ÷ 3600；费用再乘4。仅计稳定真实训练 step，不含编译、I/O、Validation、Checkpoint、重启及租用计费取整等开销。Pilot 为8步、4步暂停的功能验收，PPL 不代表最终 Base Model 质量；与不同 Tokenizer 的参考模型不能直接比较 PPL，后续可采用共同原始文本 BPB 与统一生成/任务评估。普通模式 Compile 短测153677.5369424038 tokens/s，确定性短测约低11%；两轮非严格性能消融，不将全部差异归因于确定性。

### 最新验收清单（覆盖此前历史待办）

- [x] B06.14 本地源码更新、锁定环境回归与发布（用户实测终端 PASS）。
- [x] 目标 Linux 发布身份及依赖检查，Workflow11 规定回归与必需 DDP/BF16 验证。
- [x] 333项冻结资产（62157003149 bytes）目标身份复核；此前双卡各28 GiB显存读写 PASS。未证明全部显存或长时间满载绝对稳定。
- [x] EXP001 确定性模式正常训练入口 A/A2/B、原容差严格比较、优化前后短程 Loss、显存余量、推理及候选生成（Workflow11 完整 GPU-only 成功）。
- [ ] 独立持久化备份及恢复/身份验证；不能用同实例数据盘内副本冒充独立备份。不得提前释放实例。
- [ ] 核对真实候选 YAML、发布与完整验收报告、数据/参考版本、评估协议；人工冻结并明确授权后才使用正式训练入口。
- [ ] B08：EXP001 10,705 steps 正式预训练；保存 Checkpoint、日志与训练状态；正式训练尚未启动。
- [ ] B09：模型质量评估与产物验收；用户确认通过才启动 EXP002，再 EXP003。

当前正式数据已在目标服务器并通过验证，无须重新下载或编码。GPU-only 技术验收不是备份验收；旧脚本和旧发布 ZIP 保留为历史，不再用作正式运行入口。

## 2026-11-27 — 独立备份通过与 EXP001 正式训练启动（历史快照）

证据边界：本节依据用户在本次对话提供的云端终端日志、此前验收笔记及 B08/OpenList 工具源码整理；未连接云服务器独立重跑。最后可见的训练状态为 Step 10，不代表此后实际进度。保留历史 GPU-only 报告及其 `formal_training_authorized=false`，不改写为正式许可。此次仅更新 MacBook 维护侧文档，不修改冻结源码、配置、数据或旧证据。

### 独立数据备份及故障恢复

- 冻结资产：333 项，62,157,003,149 bytes（57.89 GiB），inventory SHA256 `0f741fe7ecf9a836a27b2d6498f92a784f326efdfe605962ce9ac7b26d069129`，覆盖 EXP001/002/003。源数据留在 `/root/rivermind-data/llm_experiments`。
- 通过 OpenList 挂载 Quark，云端直传至 `/QuarkBackup/LLM_From_Scratch_to_Chat/formal_v002_backup_openlist`。不经 MacBook 转存；本地 TAR 对原始 333 项逐项校验，分为 63 个数据分卷（part000–062），另有 inventory、archive manifest，共 65 项。每项远端流式下载并计算 SHA256；不使用仅大小校验或抽样替代。全量上传与全量回验名义数据传输量约 115.78 GiB，未计重试及协议开销；不是实际计费流量。
- V1 单路上传/回验，先成功上传两份元数据及 part000。V2 默认 4 upload + 2 readback；首次复用 3/65，暂停时 11/65、8.38 GiB 已验证，日志有效吞吐 4.35 MB/s。SIGTERM 安全暂停，排空在途任务后保存进度，未强杀。
- 8 upload + 2 readback 试验：总带宽收益有限；阶段有效吞吐曾约 4.72–4.85 MB/s，但 6 个分卷 part042–047 出现 `PUT uncertain` 后 `ApiError`，OpenList 日志相应多条 PUT 在 30m0s 结束。重点怀疑超时和共享带宽，并不能确定是 Python、OpenList 还是上游接口单独造成。完成在途 part049/050 后 `FAIL: Transfer failed; verified progress preserved`，47/65、41.91 GiB 保留。
- 修复：停止旧任务后将云端外部 V2 脚本第147行 HTTPConnection `timeout=1800` 改为 `timeout=3600`，保留 `.py.bak`，py_compile 无报错；恢复 4 upload + 2 readback，PID 33039。复用已有归档与 47/65 进度，失败的六卷全部补传并 SHA256 PASS。两个参数同时调整，不能归因于单一参数。
- 最终日志 `PROGRESS 65/65 | 57.89/57.89 GiB verified | effective 4.31 MB/s | ETA 0.00h | uploaded 15.98 GiB, read back 15.98 GiB`；`ARCHIVE_READBACK_PASS`。最后一轮有效吞吐为该轮日志口径，不是整次备份平均速度。未测完整灾难恢复耗时，不宣称已从网盘重建整个原始目录。
- 凭证：`/root/rivermind-data/independent_backup_staging/quark_openlist_v002/quark_archive_backup_receipt.json`，同目录 `run_status.json`、`migration_inventory.json`、`archive_manifest.json`、`readback_progress.json`、`backup.log` 应保留。该凭证是独立归档回验证据，而非 Workflow11 原生 unpacked verify-data receipt；人工授权须明确接受。不得释放实例直至训练产物另行安全保存。

### B08 准备、正式授权与启动

- 正式发布基准保持 `LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip`，云端部署 `source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`；候选 YAML SHA256 `dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710` 不变。B08 外部工具 `/root/rivermind-data/B08_EXP001.py`，虚拟环境 `/root/rivermind-data/venvs/llm_from_scratch_to_chat`，运行目录标识 `EXP001_B0614_formal_001`。
- `prepare` 已返回 `PREPARED_NOT_AUTHORIZED`；生成 `b08_exp001/resolved_plan.json`、`EXP001_formal_frozen.yaml`、`preparation.json`。
- `authorize --accept-archive-backup` 复核冻结源数据 SHA256、备份凭证及准备计划，返回 `AUTHORIZED_BY_OPERATOR — training has NOT started`。授权只覆盖 EXP001；历史 `preparation.json` 和 GPU-only 报告不覆盖。
- `start` 返回 `Target runtime identity PASS`、worker PID 35391，日志 `/root/rivermind-data/b08_exp001/train_20261127T112406251638Z.log`。日志名时间为 UTC 2026-11-27 11:24:06（UTC+8 19:24:06），不将其冒充独立计时测量。
- 首次 `status`：`preparation.json: PREPARED_NOT_AUTHORIZED`（历史准备状态）；备份 `ARCHIVE_READBACK_PASS`；授权 `AUTHORIZED_BY_OPERATOR`；训练 `RUNNING`；worker 存活；Step 10/10705 (0.09%)，loss 8.918522834777832，tokens/s 148564.03690032466，已处理 655,360 tokens；`Latest checkpoint: (0, None)`（尚未达到 1000 步）。尚无正式 Validation 结果、最终 checkpoint、长程稳定性或模型质量结论。
- 配置保持 104,030,976 参数，16层/768 hidden/8 Q/2 KV/FFN2048/SwiGLU/vocab6400；BF16 AMP + Native DDP + deterministic + compile，双 RTX4090，micro16×accum4×DP2 = global128，context512，seed42，Muon+AdamW，LR 3e-4，warmup535；10705 steps、701562880 tokens。初期窗口吞吐不是完整训练平均值。按已验收稳态 Pilot 144964.54 tokens/s 估算净训练 1.3443h、5.38元（4元/h），不含评估、保存、编译等；正式成本待实际 wall time 与账单。

### 当时验收清单（历史快照；不作为当前待办）

- [x] 三组冻结 Tokenizer / Dataset / 语料准备及 333 项独立归档备份、SHA256 全量回验。
- [x] EXP001 B06.14 原容差 strict_repeat / strict_resume GPU 技术验收（短程）。
- [x] EXP001 正式候选冻结、归档凭证人工接受、正式授权及启动身份检查。
- [x] EXP001 首次训练指标落盘（Step 10，有限 loss、吞吐非零）。
- [ ] Step 500 首次 Validation Loss/PPL；Step 1000 首次 checkpoint；记录真实曲线、两卡利用率、LR、gradient norm、吞吐、显存及异常。
- [ ] EXP001 10705 steps / 701562880 tokens，末步 validation + checkpoint；worker `COMPLETED`、manifest `completed`，最终 `collect` 成功。
- [ ] 最终 checkpoint、Tokenizer、resolved config、manifest、CSV、日志、授权及备份证据独立持久化；检查恢复能力。旧备份仅覆盖冻结数据，不覆盖训练后权重。
- [ ] B09：固定评估文本/任务、参考权重及版本、生成协议、完整评估与系统效率报告；不同 tokenizer 的 token-level PPL 不直接比较；最终质量尚未验收。
- [ ] 用户确认 EXP001 结果后，EXP002 单独进行目标 GPU/配置/严格重复与续训验收、冻结、授权、训练及评估，随后 EXP003。不得继承 EXP001 授权。

合并入库记录：Commit `1991959`（`1991959fce938cc37d3d780e36efda8427068ed6`）；打包 `LLM_From_Scratch_to_Chat_20261127_193546.zip`（SHA256 `65d77bc5f53671d9e8b630291f69d7c62107c844710ba9bf1b4864109a928679`）。笔记已入库，不等于 B08 训练完成。

## 2026-11-27 — EXP001 正式预训练与 B09 自动化评价完成（最新状态）

证据：`Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar`（2,703,360 bytes，SHA256 `2a56222371e8d3cc1418e179b719b1329ed633752073ffa172ada577026438b7`，归档内部21个清单文件逐项哈希通过）；云端终端提供 B08 status/collect 与 B09 远端读回 PASS。已核验本地归档，不代表重新连接服务器或独立恢复远程文件。

三组冻结数据备份及 EXP001 GPU 技术验收结论保持不变。正式运行已完成，已实际通过最终模型与评价归档独立回验。B07 数据、参考报告、历史 GPU-only `formal_training_authorized=false` 不改写。EXP002/003仍须各自验收和人工授权。

- `B08_EXP001.py status`: COMPLETED，worker 退出，final step 10705；`collect`: `B08_TRAINING_ARTIFACTS_COLLECTED_B09_PENDING`，2026-11-27 13:07:25 UTC。
- 最终权重路径：`/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt`；SHA256 `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4`；约813 MiB。保留9000/10000/10705三份。
- 独立模型归档 `EXP001_B0614_final_backup.tar`，853,012,480 bytes，SHA256 `a54440810f4bca38dbb3b3fa756db895a06843803cd40e46f54f125e5c76c18a`；含 checkpoint + 14份实验文件，15/15校验 PASS；2026-11-27 13:27:42 UTC 归档及校验文件远程读回 PASS。
- 远程路径：`/QuarkBackup/LLM_From_Scratch_to_Chat/EXP001_B0614_final_backup`。B09 证据归档远程路径 `/QuarkBackup/LLM_From_Scratch_to_Chat/EXP001_B09_evidence`，终端报告 13:53:14 UTC 两文件 READBACK_PASS。V2/V3 复用原模型备份凭证，未再次远程读回模型归档。
- 备份级读回与真实整套异机恢复演练不同；未完成灾难恢复耗时测试。原57.89 GiB冻结数据归档不含新训练权重；本次权重归档独立补齐。

- [x] EXP001 完整预算、最终验证、checkpoint、collect。
- [x] 最终权重归档与 B09 证据独立远端读回（用户终端证据），本地 B09 归档校验。
- [x] Native Validation 复算、随机初始化对照与 KV Cache greedy smoke；同文本 BPB、12题诊断与160条续写已完成。
- [ ] B01 G3：160条匿名记录人工评分、分语言/解码模式汇总；未核实训练前冻结的数值阈值，不回填或事后宣称严格过门槛。
- [ ] 操作者确认 Base Model 质量、SFT 候选及准入；C00 D+ 待冻结，C01–C08 待实现和验收，C09 未授权。
- [ ] EXP002、EXP003 分别完成独立 GPU 验收、配置冻结、授权、B08/B09；Phase B 全部完成尚不能宣称。
- [ ] 补充实际平台账单、参考训练暴露等未取得证据；若需灾难恢复，单独演练并记录。

合并入库记录：Commit `12eda4a`（`12eda4a51b8c2f499ee5dbdb3d3ff1a67fc164ec`）；打包 `LLM_From_Scratch_to_Chat_20261128_101351.zip`（SHA256 `1199d6b2730447f6466fd083ecc1fe357b0d3de0ea036267a0c3d6cb68d2a12b`）。B09/C08 落地快照已入库，不等于 C08 全量续训完成。
