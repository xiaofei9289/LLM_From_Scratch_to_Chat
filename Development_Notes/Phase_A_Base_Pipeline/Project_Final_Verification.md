# LLM From Scratch to Chat — Step00–05 项目最终验收记录

> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 验收日期：2026-11-25
> 范围：Corpus → Tokenizer → Data Pipeline → GPT Model → Pretraining → Base Model Inference。
> 源码基线：`LLM_From_Scratch_to_Chat_20261125_142809.zip`，另包含此后已通过验收的 Checkpoint RNG 修复、扩展测试及 Workflows。最终归档 Commit：`b43fa7b`；Tag：`v0.1.0-base-pipeline`。
> 结论：计划内阶段性验证、整体回归测试、CPU 和 CUDA 真实语料端到端及各自内部产物一致性检查通过；Git Version Freeze 已完成。

## 1. 项目定位与验收边界

项目以从零理解 LLM 生命周期为目标，采用模块化、小白友好、尽量减少冗余和无必要防御逻辑的实现方式。借鉴 CS336 与 Nanochat 的部分设计，而非复制完整生产级训练系统。

当前已完成小型 decoder-only GPT 的预训练及 Base Model 文本续写系统。通过功能验收不等于模型质量达标；尚未实现或验收 SFT、完整 Chat Model、多轮对话、不同 Prompt 请求的并发服务、Continuous Batching、分布式训练及混合精度训练。

```mermaid
flowchart TD
    A[Step00: Raw Corpus] --> B[共享语料读取及 Train/Val 划分]
    B --> C[Step01: BPE Training]
    C --> T[Tokenizer]
    B --> D[Step02: Data Preparation]
    T --> D
    D --> E[Memmap / Index / Dataset / DataLoader]
    T --> F[Step03: GPT Model Config]
    F --> G[初始化 GPT]
    E --> H[Step04: Pretraining]
    G --> H
    H --> I[Checkpoint + Validation Loss/PPL]
    T --> J[Step05: Inference Engine]
    I --> J
    J --> K[Generation / Streaming / Same-Prompt Batch]
    K --> L[Base Model Quality Evaluation]
    L --> M[后续: Base Model Scaling]
    M --> N[后续: SFT / Chat]
```

## 2. 核心设计与阶段验收

| 阶段 | 核心职责 | 历史检查结果 |
|---|---|---:|
| Step00 Corpus | 语料获取、缓存、Parquet 读取、确定性划分 | 32/32 |
| Step01 Tokenizer | Python BPE 训练、tiktoken 编解码、词表身份 | 50/50 |
| Step02 Data Pipeline | 不可变 Dataset 版本、Memmap、三类索引、无限循环 Batch Sampler | 71/71 |
| Step03 Model | RMSNorm、RoPE、GQA、SDPA、MLP、GPT、静态 KV Cache | 95/95 |
| Step04 Training | Loss、Muon+AdamW、无状态 Scheduler、梯度累积、评估、Checkpoint、严格续训 | 124/124 |
| Step05 Inference | Loader、Sampling、Prefill/Decode、Cache 回退、Streaming、同 Prompt 批量生成 | 223/223 |
| 合计 | 历史分阶段检查 | 595/595 |

595 为前期各阶段历史验收口径，包含重复的环境和导入检查，并非独立单元测试数量。阶段性重复运行不额外累计。

### 2.1 关键设计决策

- Corpus 独立于 Tokenizer 与 Data Pipeline，消除 Step01/02 双向依赖。
- BPE 训练保留教学实现，文本编解码交给 tiktoken。
- Dataset 发布使用不可变目录和 `_SUCCESS`，通过 SHA-256 绑定 Tokenizer 与 Dataset。
- Infinite Cyclic Batch Sampler 避免固定尾部样本永久丢弃，支持按已消耗样本位置恢复。
- KV Cache 存储在 Step03，推理调度在 Step05；窗口溢出后回退到最近 context_length 个 Token 的完整 Forward。
- Muon + AdamW、Global Step 驱动的无状态 LR Scheduler、原子 Checkpoint 保存；保留随机状态及训练身份校验。
- CUDA RNG 恢复修复：在有 CUDA 状态时先初始化 CUDA，再恢复各随机状态，避免延迟初始化覆盖已恢复状态。
- InferenceEngine 一次加载，多次生成；Streaming 使用 UTF-8 增量解码；Batch Generation 采用 Single Prefill + Cache Replication + Batch Decode，仅支持同一个 Prompt 的多个候选结果。

## 3. 整体自动化回归测试

执行命令：

```powershell
uv run --no-sync python -m pytest Test/ -v
```

以上为冻结时的历史命令；当前 Test 已按 Phase 分目录，如需单独复验 Phase A，使用 `uv run --no-sync python -m pytest Test/test_phase_A/ -v`。以下数字保留为历史验收记录，不代表本次目录调整后的新结果。

Windows / Python 3.12.13 / pytest 9.2.0 实际结果：`140 passed in 6.27s`。

| 测试文件 | 通过数量 |
|---|---:|
| test_step00_corpus.py | 10 |
| test_step01_tokenizer.py | 13 |
| test_step02_data.py | 15 |
| test_step02_corpus_integration.py | 1 |
| test_step03_model.py | 30 |
| test_step04_training.py | 33 |
| test_step05_inference.py | 37 |
| test_end_to_end.py | 1 |
| 总计 | 140 |

无失败、错误或跳过。人工小语料端到端测试已包含在其中。与历史 595 项存在覆盖重合，不将两者相加宣称为独立测试数。

## 4. 真实语料 End-to-End Verification

### 4.1 运行环境与配置

- 验收入口：`Workflows/Phase_A_Base_Pipeline/end_to_end/workflow01_verify_end_to_end.py`
- 命令：`uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.end_to_end.workflow01_verify_end_to_end`
- Windows 项目：`D:\01_cs336nanochat`
- 两次运行均为 PyTorch 2.15.0+cu132 / FP32：CUDA（RTX 3060 Ti，v001）及 CPU（v002）。
- CPU 复验命令：`uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.end_to_end.workflow01_verify_end_to_end --device cpu --version 2`。
- 原始数据：https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet
- 允许复用原始 Parquet 下载缓存，重新创建全部派生产物。
- Seed 42；val_ratio 0.1；Train/Val 选取 1000/100 篇文档；BPE 训练字符上限 300000，文档字符上限 2000；词表 1024。
- GPT：context_length 128，d_model 64，n_layers 2，n_heads 4，n_kv_heads 2，d_ff 128，SwiGLU，权重共享；参数量 139584。
- Micro Batch 4，Gradient Accumulation 2，Effective Batch 8，200 Optimizer Steps；每步 1024 Token 位置，累计 204800 Token 位置（并非独立 Token 数）。
- AdamW/Muon LR 均为 0.003，Warmup 10，Min LR Ratio 0.1，Gradient Clipping 1.0，评估/保存间隔 50，num_workers 0；完整有限验证集评估。

### 4.2 数据与训练结果

| 数据 | Train | Validation |
|---|---:|---:|
| Documents | 1000 | 100 |
| Token IDs | 183024 | 18809 |
| Samples | 1429 | 146 |

所选 Train/Val 文本无精确文本交集；不等于已验证所有语料的近重复、语义重复或测试集污染。

| Global Step | CUDA Loss | CUDA PPL | CPU Loss | CPU PPL | Loss 绝对差（显示精度） |
|---:|---:|---:|---:|---:|---:|
| 0 | 6.932615 | 1025.171775 | 6.932615 | 1025.171722 | 0.000000 |
| 50 | 5.597799 | 269.831907 | 5.597899 | 269.858949 | 0.000100 |
| 100 | 5.065868 | 158.518023 | 5.065909 | 158.524403 | 0.000041 |
| 150 | 4.870831 | 130.429305 | 4.870876 | 130.435149 | 0.000045 |
| 200 | 4.797223 | 121.173410 | 4.797262 | 121.178159 | 0.000039 |

CUDA Loss 下降约 30.80%，PPL 下降约 88.18%。CUDA E2E 的所有评估点在终端显示精度内与此前 Step04 v002 一致；CPU 独立复验的最终 Loss 仅相差 0.000039（约 0.00081%），最终 PPL 相差 0.004749。两设备的数据规模一致，跨设备训练指标近似一致，但没有独立比较产物指纹或模型权重，不能认定跨运行逐元素相等。

### 4.3 12 项验收

| # | 实际检查 | CPU | CUDA |
|---:|---|---|---|
| 1 | 真实语料读取、选取数量、Train/Val 精确文本无交集 | PASS | PASS |
| 2 | 新 Tokenizer 连续 ID、身份、Unicode Round-trip | PASS | PASS |
| 3 | 新 Dataset 发布及两个 split 的 Tokenizer 指纹 | PASS | PASS |
| 4 | Training Batch Shape、Token 范围、X/Y Shift | PASS | PASS |
| 5 | 初始 Validation Loss/PPL 有限 | PASS | PASS |
| 6 | 四个 Checkpoint 发布，无临时文件 | PASS | PASS |
| 7 | Checkpoint 配置、身份、训练状态、权重更新 | PASS | PASS |
| 8 | 完整验证指标有限，最终 Loss 低于初始值 | PASS | PASS |
| 9 | 推理 Loader 精确恢复最终权重与配置 | PASS | PASS |
| 10 | Greedy、Streaming、Batch、No Cache 文本一致 | PASS | PASS |
| 11 | 固定 Seed 的 Top-K 重复生成与 Streaming 一致 | PASS | PASS |
| 12 | 原始语料、新 Tokenizer、Dataset、Checkpoint 身份不变 | PASS | PASS |

两次运行均输出 `Checks: 12/12 passed` 和 `End-to-End Verification: PASSED`。按设备计共 24/24 次检查通过，为同一组 12 项标准在两个设备上的执行结果，而非 24 个不同测试用例。

| 运行版本 | 设备 | 检查 | 全流程耗时 |
|---|---|---:|---:|
| v001 | CUDA | 12/12 | 7.10 s |
| v002 | CPU | 12/12 | 18.14 s |

CUDA 端到端耗时约为 CPU 的 39.14%，加速比约 2.55x。包含语料处理、Tokenizer、数据准备、预训练、评估和推理，不是独立训练吞吐量基准；每个设备仅测量一次。

三个 Prompt（Once upon a time、The history of the city、The earth is）的 Greedy 文本在两设备日志中一致。Top-K 文本不同，但各设备内部固定 Seed 的生成与 Streaming 一致；跨设备随机数序列及独立训练权重不要求完全一致。

### 4.4 输出及产物一致性

```text
outputs/verification/end_to_end/v001/
├── tokenizer.json
├── dataset/
│   ├── _SUCCESS
│   ├── train.bin / train.offsets.bin / train.meta.json
│   ├── val.bin / val.offsets.bin / val.meta.json
│   └── indices/
├── checkpoints/
│   ├── checkpoint_step_50.pt
│   ├── checkpoint_step_100.pt
│   ├── checkpoint_step_150.pt
│   └── checkpoint_step_200.pt
├── validation.csv
├── generation.csv
└── verification.json
```

实际 Workflow 重新计算 Tokenizer SHA-256、完整 Dataset SHA-256、原始 Parquet SHA-256、Checkpoint 文件 SHA-256，并检查 Checkpoint 记录与本次新产物一致。终端报告确认通过。上述目录结构也适用于 CPU 复验的 `outputs/verification/end_to_end/v002/`。路径依据 Workflow 及用户运行日志；两次 E2E 的实际文件均未上传，未独立复算其指纹或读取各自的 `verification.json`。此前 Step04 v002 的旧指纹不能替代本次新产物指纹。

## 5. 重点专项验证与性能基线

### 5.1 严格断点续训

CPU/CUDA FP32，各自独立连续训练 12 步，与第 6 步中断、退出新进程并恢复到第 12 步比较。修复后 18/18 通过，最终模型最大绝对误差 0，优化器、RNG、Sampler 位置及逐步指标一致。适用本次固定设备、训练计划、确定性设置与单设备 FP32；不推广为跨硬件或分布式的严格等价保证。

### 5.2 KV Cache / Batch 性能

真实 Step200 模型，Prompt 64 Tokens、每行生成 32 Tokens、预热 2 次、正式 20 次，性能仅为诊断指标。

| 设备 | 无 Cache 单行吞吐 | 有 Cache 单行吞吐 | 单行加速比 |
|---|---:|---:|---:|
| CPU | 858.76 | 1450.88 | 1.689x |
| RTX 3060 Ti | 593.75 | 577.58 | 0.973x |

| Batch Size | CPU Batch+Cache tokens/s | CPU 加速比 | CUDA Batch+Cache tokens/s | CUDA 加速比 |
|---:|---:|---:|---:|---:|
| 1 | 1776.57 | 1.002x | 615.01 | 1.002x |
| 2 | 3211.47 | 1.804x | 1187.52 | 1.976x |
| 4 | 6143.46 | 3.490x | 2335.01 | 3.920x |
| 8 | 10920.22 | 6.183x | 4578.87 | 7.742x |

Batch 吞吐为所有候选结果合计，加速比分母为同 Batch Size 串行+Cache。不同专项基准运行的绝对耗时存在波动；不要把两个独立基准直接混用。GPU 单行 Cache 未加速可能与小模型及运行开销有关，未通过 Profiler 确认。

### 5.3 Generation Quality

Step05.8 完成四个 Checkpoint × 六个 Prompt × 四组采样，共 96 条生成结果，评估流程 10/10 通过。实际输出仍存在重复高频 Token、拼写错误与语义不连贯。当前 Base Model 未达到成熟语言生成质量。E2E 三个 Prompt 的 Greedy/Top-K 结果也呈现相同局限。Sampling 改变选词方式，不能替代模型训练。尚未收到 Step05.8 四个评估报告，因此不编造 Distinct-1、Distinct-2、Adjacent Repeat 的统计值。

## 6. 最终验收状态

| 项目 | 状态 |
|---|---|
| Step00–05 阶段性验收 | 595/595 历史检查通过 |
| Overall Regression Test | 140/140 通过 |
| Real Corpus End-to-End | CPU 12/12、CUDA 12/12，合计 24/24 |
| Artifact Consistency | 已包含在两次 E2E 检查内，各自通过 |
| Final Development Notes | 本文已整理 |
| Git Version Freeze | 已完成：Commit `b43fa7b`，Tag `v0.1.0-base-pipeline` |

## 7. Git Version Freeze 建议

在项目根目录检查 `git status --short` 和 `git diff`，确认当前核心文件、全部 Test、Workflows、Development_Notes 及依赖锁文件是通过验收的版本。旧源码快照的 `.gitignore` 未覆盖 `datasets/` 和 `outputs/`；先查看当前实际文件，确认生成目录不包含需要提交的源码后，可追加以下规则：

```gitignore
/datasets/
/outputs/
/.pytest_cache/
```

已有跟踪的产物不会因 `.gitignore` 自动取消跟踪；先检查 `git ls-files -- datasets outputs`，如有内容需另行判断，不直接执行删除。分别备份 CUDA v001 与 CPU v002 的验收产物，特别是 `verification.json`、评估 CSV、Tokenizer 和 Checkpoint。

```powershell
git status --short
git diff --stat
git add -- Step00_corpus Step01_tokenizer Step02_data Step03_model Step04_training_pipeline Step05_inference_pipeline Test Workflows Development_Notes README.md pyproject.toml uv.lock .python-version .gitignore
git diff --cached --stat
git diff --cached --check
git commit -m "Complete and verify base model training and inference pipeline"
git tag -a v0.1.0-base-pipeline -m "Step00-05 verified base pipeline"
git log -1 --oneline
git status --short
```

冻结内容提交：`b43fa7b`。附注 Tag：`v0.1.0-base-pipeline`（指向含本 Commit ID 记录的提交）。本地未强制推送远程；若远程已有同名 Tag，应换名而非覆盖。

## 8. 后续路线

冻结当前功能基线后，再开启 Base Model Scaling 实验：固定验收基线，制定更大模型、更多独立语料、训练 Token 预算与显存约束；通过 Loss/PPL、固定 Prompt 生成评估选择 Base Model。具备基本语言能力后再进入 SFT 和 Chat Pipeline。新实验不覆盖本次验收产物或改变已有测试的通过标准。

## 9. 相关开发记录

- `Development_Notes/Phase_A_Base_Pipeline/Step00_corpus.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step01_tokenizer.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step02_data.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step03_model.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step04_training_pipeline.md`
- `Development_Notes/Phase_A_Base_Pipeline/Step05_inference_pipeline.md`
- `Development_Notes/Phase_A_Base_Pipeline/Project_Final_Verification.md`（本文）
