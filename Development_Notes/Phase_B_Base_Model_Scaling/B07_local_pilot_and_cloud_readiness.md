# B07-A / Cloud Readiness — 实施与验收手册

> 基准：113445.zip + 合并补丁。实现已交付，真实语料与用户锁定环境待验收；真实多卡统一云端。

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

## 2. 本地安装及回归
在项目根目录应用补丁（无删除）。备份或独立 Git commit。保持原有本地 Windows torchrun 兼容性调整。
```powershell
uv lock --check
uv sync --locked --inexact
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb09_local_pilot.py -v -rs
uv run --no-sync python -m pytest Test -q -rs
```
真实多卡不执行；CPU Gloo 可按本地支持情况执行。Triton 不可用时测试会跳过，不能称 CUDA compile 已通过。测试报告需记录所有失败、跳过、排除项。

## 3. 配置真实小语料
复制 `Experiment_Settings/pretraining_configures/local_pilot_tiny.yaml` 到 `outputs/local_pilot.yaml`（如 outputs 不存在先创建）。填写 `preparation.source.train_source` 和独立 `val_source`，支持 TXT/JSONL/Parquet，路径相对项目工作目录或绝对路径。没有独立 val_source 时使用现有确定性 hash split。验证集必须有足够 Token 构造 context_length 的样本。用几十至几百篇小文档即可，实际数量与词表/样本构造有关。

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

## 4. 一键 Pilot（本地单设备）
```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow06_local_pilot --config outputs/local_pilot.yaml --prepared-dir outputs/prepared/local_pilot_v001 --run-id pilot_001 --steps 4 --pause-step 2 --device cpu
```
`prepared-dir` 与 `run-id` 必须是新目录/标识。workflow06 先调用 workflow05，再以两个独立 Python 进程分别训练到暂停步和严格恢复到最终步，最后使用现有 InferenceEngine 加载 Run 的词表快照生成 8 token。该短训练仅验证功能，不要求生成有意义文本。连续训练与恢复权重/优化器一致性另由专项测试比较。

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

## 5. 正式数据准备（待确认来源）
对三个候选 YAML 分别填写正式语料，明确 tokenizer max_chars，保持现有 model/budget。EXP001 target_tokens 仍为空；禁止擅自冻结。
```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data --config Experiment_Settings/pretraining_configures/exp002_nanochat_185m.yaml --prepared-dir outputs/prepared/exp002_v001
```
- `source_manifest.json` 固定读取文件列表、路径、字节数、SHA256；HF 网络 URL 必须在正式前固定 40 位 commit 的 `/resolve/<sha>/`，或先用成熟 Hugging Face Hub 客户端按固定 revision 下载再使用本地文件。当前不新增 huggingface_hub 依赖、不替换 Step00 既有 HTTP 下载。
- `corpus_audit.json` 使用 SQLite 磁盘哈希表统计实际读取/限制范围内的文档、字符、UTF-8 字节、同 split 重复及跨 split 精确全文重合。训练/验证或训练/benchmark 全文重合直接拒绝。空值和空文档已经由现有 Reader 过滤，不能从此统计推断原始缺失比例。无近似/子串重复检查，不等于完整污染检测。
- `benchmark_sources` 填真实独立评估文本，使用相同 reader 文本字段。正式评估集及文本协议需另行冻结；不能把占位 benchmark 文档作为最终证据。近似重复或长文中含评估题时，可按风险调用现成去重工具并做针对性评估。
- 实际数据统计包括原始编码 token、样本数、可用训练 token（sample_count × context_length）。Effective Epochs = planned_tokens / usable_train_tokens，解释循环采样重用次数，不代表独立文档轮次，也不等于准确的唯一 token 数。
- 大规模 SHA、SQLite 审计及 Python BPE 消耗需测量；准备前后原始文件各扫描一次，且会校验生成数据。不要使用 20 亿字符默认值盲目训练 BPE。

## 6. Cloud Readiness
正式预算与独立评估文本准备后：
```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow07_check_cloud_readiness --config outputs/prepared/exp002_v001/prepared_experiment.yaml --world-size 4 --plan-only
```
无 GPU 可以做上述 plan-only；会检查来源文件、数据指纹、词表/上下文、精确审计、计划 token、有效轮数及 checkpoint 磁盘估算。磁盘粗估按参数数 × 12 字节 × 峰值文件数，不保证实际磁盘足够（序列化元数据、数据、临时文件及缓存另需空间）。

云端去掉 `--plan-only`，如计划开启 compile 加 `--require-compile`。调用既有环境验证入口、CUDA / NCCL / GPU 数量 / BF16 / Triton 能力检查。该步骤不能证明真实通信可用，也不代替四卡测试。迁移机器路径变化时应在新环境生成准备配置或按实际绝对路径重新验证身份，不直接使用 Windows 绝对路径。

## 7. B07-B 云端实测和正式 Go/No-Go
按 Pending_Verification C01–C13 执行：四卡 FP32/BF16 DDP、Strict Resume、实际推理、FlashAttention/GQA/compile、通信精度、I/O、显存和吞吐，三组实际模型规模及真实语料。不要只验证微型模型。实测后冻结 GPU、batch、tokens、warmup、预算、参考权重、评估协议、代码 commit。失败或未验收不得运行 `--confirm-formal`。该开关是人为确认，不自动替代验收证据。

## 8. 后续非本批实现
- B07-B 性能分析：profile 每步 loss 同步、Python BPE、Memmap→List→Tensor、Index Builder；有证据才进行 NumPy 向量化或 Rust 后端替换。
- B09：统一同一原始评估文本、BPB / Log-Likelihood 评分与 lm-evaluation-harness 适配，预训练前先冻结评估协议。不同 tokenizer 的 PPL 不直接横向比较。
- Phase C/D：Chat Template、Assistant Loss Mask、有效监督 Token 加权、通用 stop_token_ids、多轮对话状态与上下文；共享现有训练/推理系统。
- FSDP/ZeRO/TP/PP、高级推理调度继续暂缓；不自研优化器或通信算子。
