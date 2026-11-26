# B07-A / Cloud Readiness — 实施与验收手册

> 当前基准：`LLM_From_Scratch_to_Chat_20261126_162254.zip`。B07-A.1 已通过 Linux 双卡 FP32 环境与功能验收，B07-A.2 真实小语料 CPU/单卡 FP32 Pilot 已通过；当前 B07-A.3.1 Corpus Selection。正式四卡、原生 BF16 和实际规模性能仍待 B07-B。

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

## 5. B07-A.3 正式数据准备（当前：5.1 Corpus Selection）

先复核 [B03 Corpus Selection](B03_corpus_selection.md) 的三组候选；不可直接把 WikiText-2 用作正式对标语料。EXP001 使用 MiniMind2 `pretrain_hq.jsonl` 候选，EXP002 使用固定 FineWeb-Edu shuffle 分片，EXP003 核实经典 d20 历史数据版本后决定独立 manifest（原始缓存可复用）。先核对远端元数据、许可、文件列表、容量及 egress，再小批下载；不在此阶段冻结正式训练 Token 数。
对三个候选 YAML 分别填写正式语料，明确 tokenizer max_chars，保持现有 model/budget。EXP001 target_tokens 仍为空；禁止擅自冻结。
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

之后使用 `uv run --no-sync ...`，或 `uv run --locked --extra hf ...`。不要求所有训练节点都安装下载 SDK；只在使用 HF URI 的准备节点安装。WikiText-2 真实 Hub 下载及离线路径复用已验收；正式大语料下载、缓存容量及吞吐仍待验证。若需要更换 SDK 版本，应先锁定并复验。

当前服务器项目盘可用约 19.54 GiB、`/root/rivermind-data` 可用约 97.85 GiB（验收时记录，并非实时值）；本次 tiny Pilot 已实际使用数据盘独立目录，正式大型数据/缓存/Checkpoint 应按实际容量放到数据盘并备份。释放实例可能丢失数据盘内容，不把镜像当作数据盘备份。

### Dataset 向量化优化

- Sample Index：直接从 offsets 取得文档长度，`np.cumsum` 计算全局文档边界，`np.searchsorted(side="right")` 批量找到边界；每 100 万个样本边界分块，控制额外临时数组。Document/Shuffle Index 的 RNG 与语义不变。
- Dataset：Memmap 文档切片 → `np.concatenate(..., dtype=np.int64)` → `torch.from_numpy` → X/Y。只保留文档切片列表，不再创建逐 token 的 Python int；生成的新数组可写且独立于原 Memmap，Tensor 共享该数组内存。跨文档、最后一个 token、uint16/uint32、样本长度及顺序保持一致。
- 无数据格式变更，无需重建既有不可变 Dataset；新数据仍使用独立版本目录。实际 IO、GPU 利用率和训练吞吐待 B07-B 验收；Python BPE 和每 Step 指标同步暂不修改。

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
