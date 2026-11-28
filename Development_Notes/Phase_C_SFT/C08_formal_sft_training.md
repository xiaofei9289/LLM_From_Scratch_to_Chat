# C08 — EXP001 Formal SFT Training（精简执行方案）

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

> **2026-11-28 最新：** C08 18262/18262 已完成，C09.02 正式 FP32 Assistant NLL `1.9959423281987552` / PPL `7.359134481466114` 已归档（见 [C09](C09_sft_evaluation.md)）。本地 Phase C 含于139/139联合回归；正式生成与人工审核仍待执行，夸克增量最终回验及历史源码归档待确认。不重跑 C08 或正式定量评估。

> **阅读顺序：** 以上最新实测状态及最新验收清单优先；下方旧状态、候选交付结果、计划及命令均按当时记录保留，不再作为已完成事项的待办。设计约束仍有效。

> **最新状态（2026-11-28，基于 `LLM_From_Scratch_to_Chat_20261128_111133.zip` 及最新云端终端报告）：** EXP001 Base 10705/10705、SFT `formal_001` 18262/18262 均已完成训练；SFT 最终权重云端本地归档及复制校验通过，夸克增量备份正在执行（旧333项冻结数据、63个分卷及 Base 归档已复用历史回读证据，新增资产尚未确认 PASS）。MacBook D01–D05 已通过 Phase C+D 41/41，Tiny Model 接口 smoke 通过；C09 全量 Assistant 评估、D06 正式模型集成及联合人工质量审核待执行。当前维护快照 SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`，合并入库 Commit `14ac456`（`14ac4568e96a7cd2f68ad0fa6f0598fd4b874010`）；对应打包 `LLM_From_Scratch_to_Chat_20261128_111133.zip`。历史 B0614 训练版本、formal_001 数据/配置/权重不变。先完成外部备份与源码身份核对，再归档历史训练版本并在原工作目录继续开发；不永久维护两套目录，不重跑旧 run 的 prepare/check 或训练。EXP002/003 不自动继承授权。以下旧记录为历史快照，以本段及最新追加记录为准。

> **历史版本记录（保留原文；不得作为当前待办）：**

**2026-11-27 当前状态：** C01–C07 短程技术验收通过（用户实际终端日志）；C08 准备工具已交付，正式语料未下载/编码、正式训练未开始、未授权。以最新 221030 项目快照 + 一键验收适配包 + GPU PASS 笔记更新包为维护侧基准。B0614 预训练发布及 B08 产物保持不变。

## 1. 目标与范围

优先完成 EXP001 104.03M 的第一个完整 Chat Model，仅做一组正式全参数 SFT，不再安排 LR/优化器/数据混合/精度/单卡性能等额外对照，也不重复 C01–C07 全套 CPU/GPU 验收。参考 MiniMind2 精简训练路线；不宣称完全复现官方权重，不引入 Mid-training、LoRA、DPO、GRPO、Packing。自研 D++ 训练器、Chat Engine 与公共训练工具不修改；本次仅优化 Step06 模板批量编码和数据写入。

- C08.01：Formal Data Preparation（下载、基础审计、确定性划分、离线编码）。
- C08.02：Formal Training Configuration（由实际数据统计生成可直接运行的 YAML，冻结身份，人工确认）。
- C08.03：Formal SFT Training（首 20 步即为正式训练，检查正常后继续，不另跑 Performance Pilot）。
- C09：正式 SFT 模型评估，后续开展；Phase D/E/F 不在本次交付范围。

## 2. 固定输入资产

| 资产 | 身份 |
|---|---|
| Base | EXP001 104,030,976 参数，Step 10705 |
| Checkpoint SHA256 | `94f40fe0039aedf7fb99bd8f7c9ef1de4b30a583ca9103bb30eef5c33f3047a4` |
| Tokenizer SHA256 | `f22703d1d4cec612a421a268bf1161f6ec30839b7126a05a301f1c62f3ad17a3` |
| 模型 | 16 layers / 768 hidden / Q8 / KV2 / FFN2048 / SwiGLU / vocab6400 / context512 |
| SFT 语料 | `jingyaogong/minimind_dataset/sft_mini_512.jsonl` |
| HF revision | `a248e68061227acb720f57197569e2964c938d6e` |
| Raw SHA256 | `475039fa9b80ad365bc23d837b1a7695c7c680d950713a91359621fbb7607852` |
| 参考文件 | https://huggingface.co/datasets/jingyaogong/minimind_dataset/blob/a248e68061227acb720f57197569e2964c938d6e/sft_mini_512.jsonl |

语料约 1.23 GB，身份取自此前参考研究的固定公开文件记录，本次未下载实测；实际文件不匹配即停止。语料许可及上游来源须由操作者核实；仓库许可不能自动等同于全部上游数据的商业授权。

## 3. 实现与数据策略

新增 `Workflows/Phase_C_SFT/workflow02_prepare_formal_sft.py`（`prepare`、`check` 两个子命令），复用已有 HF 下载器、Conversation Normalization、Chat Template、SFT Data Preparation 与 Checkpoint loader。新增 `Experiment_Settings/sft_configures/exp001_sft_formal_template.yaml`（固定策略模板，不直接提交给 Trainer）及专项测试 `Test/test_phase_C/test_phasec02_formal_sft.py`。

1. 真实 Base/Tokenizer 身份、step 和架构检查；固定 HF revision 下载（已有原文件时 `--raw-file`），SHA256 校验。
2. 逐行读取 `conversations`，转换为 `messages`，复用现有角色规则；过滤空行、非法 JSON、非法角色/空内容及无法合法编码为 UTF-8 的记录。首个 system 按既有协议并入 user。普通正文保留，不做重写。
3. 调用实际 BPE + Chat Template，完整对话长度以 `len(ids)-1 <= 512` 为准；过滤超长，不切断回答。对编码后完整对话的 SHA256 精确去重；按种子 42 + 编码身份哈希分桶，validation 目标 0.5%（实际比例略有差异），保证相同编码对话不会跨集合。
4. 方案 C：每批 1024 条原始行（可调），规范化后将消息正文交给 Tokenizer 的 `encode_batch(..., num_threads=8, allow_special=False)`，按原顺序拼装模板与 Mask。主线程去重、划分并直接调用共享 `open_sft_writers` 写入 memmap + offsets + meta + uint8 mask；不再对已保留对话进行第二次 BPE。JSONL 仍用于追溯；关闭文件后计算其 SHA256，复用 `finalize_sft_data` 生成原格式 manifest，再验证计数和文件哈希。原独立 `prepare_sft_data` 接口仍保留。报告记录长度分位数、样本数、单/多轮、有效监督 Token、Padding、重复/非法/超长样本数，另记录提及 MiniMind 的回答数量。只做精确去重，不声称已完成近重复、语义质量或全量预训练/评测集污染排查。语料中参考模型身份回答原样保留，不承诺模型自我身份准确。`review_samples.jsonl` 每 split 最多 10 条确定性抽样供人工审阅，可能包含原始语料敏感内容，仅在受控目录查看。
5. 数据输出使用临时目录完成后整体发布，已有目录默认拒绝覆盖；同一数据的合法复用用 `--reuse-prepared`，重新核对数据/审计身份。大规模实际处理时间、RAM 尚需云端实测，避免占系统 overlay，使用数据盘。
6. 自动生成 `formal_sft.yaml` 和 `training_plan.json`，记录真实 Base/Tokenizer/manifest/config/source SHA256。`check` 复核身份、2 张可见 CUDA GPU、native BF16、NCCL、最低磁盘余量、Triton fusion 配置。`--reviewed` 是人工授权声明（B09 人工质量、语料抽查及许可均已确认）；不会自动证明质量，不会调用训练入口。未传时 `C08_REVIEW_PENDING`、无启动命令；传入且前置检查通过时 `C08_READY_FOR_FIRST20`，仅为允许启动正式任务，不是训练完成。

## 4. 正式参数（无需超参数搜索）

| 参数 | 策略 |
|---|---|
| Optimizer / Loss | 全参数 AdamW / Assistant-only CE / Global Token Mean |
| Precision / Parallelism | BF16 AMP / Native DDP，2 GPU，FP32 gradient communication |
| Compile / Deterministic | true / true；保留其余性能开关关闭，不增加新的融合策略 |
| Context Length | 512；固定右 padding，不 packing |
| Micro Batch / Accumulation | 16 / 2（默认每卡） |
| Global Batch | 2 × 16 × 2 = 64 条对话/optimizer step |
| Epochs | 目标约 1 个完整数据遍历 |
| Peak LR / Scheduler | 5e-5；现有 Linear Warmup + Cosine Decay；warmup floor(3% steps)，最小 LR 比例 0.1 |
| Weight decay / Betas / Clip | 0.01 / [0.9, 0.95] / 1.0 |
| Seed / Workers | 42 / 0（简单稳定，避免新增 worker 行为） |
| Evaluation | 每 500 步及最后一步；训练期间最多 20 batch，每 batch 8；C09 再全量 FP32 评估 |
| Checkpoint | 每 500 步、暂停步、结束步；保留最近 3 份；CSV 每 10 步及首末步 |
| Triton FP Fusion | `TRITON_DEFAULT_FP_FUSION=1`（此前日志中的默认开启行为显式化，避免隐式版本变化） |

未由用户逐项指定的补充参数为工程默认决策，不是 MiniMind2 发布权重的已知实际训练参数。16×2 的真实显存、编译、吞吐尚未实测。首次训练的前 20 步用于确认；不额外运行独立 Pilot。

设审计后 train 有 N 条对话，Global Batch B=64，则 max_steps=ceil(N/B)。循环 sampler 保证覆盖每条对话，末批补足最多 B-1 条（若 N<B，重复次数为 B-N）；计算位置数为 steps×B×512。审计报告给出单遍真实监督 Token 数，预算另给出最后补足部分的监督 Token 上界。实际监督 Token 与计算吞吐由训练记录核算。禁止把原始文件字节、样本长度名 512 或预训练 token 数直接当作 SFT 预算。正式 steps 和耗时现在不能编造。

## 5. 操作命令（Linux 当前项目 / 现有数据盘环境）

将本次补丁按相对路径合并到当前维护项目，不覆盖 B0614 冻结 release，不建立新环境。MacBook 及 Linux 运行 `uv run --no-sync python -m pytest Test/test_phase_C -q`，覆盖数据接口与 SFT/Chat 回归；不要求重复完整 GPU 验收。

```bash
uv run --no-sync python -m pytest Test/test_phase_C/test_phasec02_formal_sft.py -q
```

### 5.1 云端环境及路径

```bash
cd /root/LLM_From_Scratch_to_Chat
export UV_PROJECT_ENVIRONMENT=/root/rivermind-data/venvs/llm_from_scratch_to_chat
export PATH="$HOME/.local/bin:$PATH"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export CUDA_VISIBLE_DEVICES=0,1
export TRITON_DEFAULT_FP_FUSION=1
BASE=/root/rivermind-data
CKPT="$BASE/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt"
TOKENIZER="$BASE/b08_exp001/results/run_tokenizer.json"
DATA="$BASE/sft_datasets/exp001_minimind2_mini512_v001"
RUN="$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001"
uv lock --check
uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
```

`uv sync --locked --inexact --extra hf --group dev` 仅在环境缺少依赖时执行；本补丁没有新增依赖或锁文件变更。不要删除共享数据盘虚拟环境。确保命令使用当前源码，不从旧发布目录运行。

### 5.2 一键准备正式数据和配置（不训练）

```bash
uv run --no-sync python -m Workflows.Phase_C_SFT.workflow02_prepare_formal_sft prepare \
  --base-checkpoint "$CKPT" \
  --tokenizer "$TOKENIZER" \
  --storage-dir "$BASE/sft_raw" \
  --output "$DATA" \
  --run-dir "$RUN" --encode-batch-size 1024 --num-threads 8
```

若之前已经下载同一原始文件，可追加 `--raw-file /实际路径/sft_mini_512.jsonl`（SHA256 仍必须通过）。若仅重新生成配置、数据准备已经成功，则追加 `--reuse-prepared` 并使用尚不存在的新 `--run-dir`，不用重复编码/下载。准备中断时临时目录会在正常异常退出时清理；强制 kill 后可能遗留隐藏 staging 目录，只清理确认未使用的临时目录，不删除已完成数据或父模型。

预期状态：`C08_DATA_AND_CONFIG_READY_REVIEW_PENDING`。

```text
$DATA/
  train.jsonl / val.jsonl
  rejected.jsonl
  review_samples.jsonl
  audit_report.json
  dataset/ (manifest.json, _SUCCESS, train/val binary/index/mask/meta)
$RUN/
  formal_sft.yaml
  training_plan.json
```

### 5.3 最后检查与授权（不训练）

```bash
cat "$DATA/audit_report.json"
cat "$DATA/review_samples.jsonl"
cat "$RUN/formal_sft.yaml"
cat "$RUN/training_plan.json"
```

完成 B09 已归档的盲评人工质量判定（见 `Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar` 内 `blind_review.csv`、报告和协议；按原协议记录人工结论，保留 key 不提前解盲）。核对上述抽样数据与许可、异常过滤比例、样本量与预算是否可接受。无需新的大规模研究/对照实验。保留 C07 原始证据及 pilot checkpoint；本地最新代码及笔记建议 Git 提交并记录身份，未提供真实提交 ID 不编造。

未确认时可执行 `check --run-dir "$RUN"`（不带 `--reviewed`）；全部确认后执行一次即可：

```bash
uv run --no-sync python -m Workflows.Phase_C_SFT.workflow02_prepare_formal_sft check \
  --run-dir "$RUN" --reviewed
```

预期：`C08_READY_FOR_FIRST20`。生成 `$RUN/readiness.json`，包含精确 start/resume 命令和运行环境记录。此检查是工作流门槛，底层 `post06_sft_train` 仍为通用训练入口，不会强制读取 `readiness.json`；不要绕过准备、检查和人工确认直接运行。正式训练前不要再改生成的 YAML、源码、路径、数据或数值环境，否则需重新生成计划并检查。未达到 8 GiB GPU 空闲的最低检查会失败；通过也不保证 micro batch16 实际显存足够。

## 6. 正式训练入口（准备包不自动执行）

`readiness.json` 中已生成可复制命令。也可按下述方式手动启动（仅在 readiness 通过后；正式真实数据预计 max_steps>20，否则使用自动生成的命令，无暂停）：

```bash
uv run --no-sync torchrun --standalone --nproc_per_node=2 \
  -m Step06_post_training.post06_sft_train \
  --base-checkpoint "$CKPT" --dataset "$DATA/dataset" \
  --config "$RUN/formal_sft.yaml" --num-workers 0 --stop-after-step 20
```

检查 `$RUN/checkpoints/training_metrics.csv`，确认 Loss/Gradient Norm/显存/吞吐/监督 Token 数和 `checkpoint_step_20.pt` 正常（第 20 步由 pause 强制保存，不需改 checkpoint_interval；未到 eval_interval 时不强制训练内评估）。第一步 compile 预热不代表稳定吞吐，基于后段记录估算时间/成本；不能保证当前样本规模下 Loss 单调下降。检查通过后从同一个正式任务继续：

```bash
uv run --no-sync torchrun --standalone --nproc_per_node=2 \
  -m Step06_post_training.post06_sft_train \
  --base-checkpoint "$CKPT" --dataset "$DATA/dataset" \
  --config "$RUN/formal_sft.yaml" --num-workers 0 \
  --resume "$RUN/checkpoints/checkpoint_step_20.pt"
```

后续异常中断恢复最新已保存的 step（原训练入口要求最新 checkpoint），不要覆盖历史输出。若首段 OOM，停止并使用新的 run 目录、`prepare --reuse-prepared --micro-batch-size 8 --accumulation 4` 重新生成等 Global Batch 配置，重新 check，从 Base 启动，不跨配置 resume。调整精度、并行拓扑、compile 等关键数值路径时须针对变更重新验证。正式训练完成后独立备份最终 SFT checkpoint / tokenizer / 数据 manifest / YAML / plan / readiness / CSV 并计算 SHA256，再进入 C09；不在本次准备阶段自动执行。

## 7. 本次交付测试与剩余证据

实际执行：`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest Test/test_phase_C -q` → **15 passed, 2 skipped in 8.95s**。新增 6 项通过；历史 SFT 9 项通过、2 项因当前交付环境无 tiktoken 跳过。测试中实际小语料离线编码、去重、划分、配置生成及篡改拒绝；CUDA/NCCL/BF16 preflight 分支使用测试替身，不是新 GPU 验收。交付环境 PyTorch 2.10.0+cpu / Python 3.13，未在用户锁定环境完整回归、未下载正式语料、未计算真实样本预算、未实际生成云端正式 YAML、未启动 SFT。用户既往 11/11 Phase C 与真实 GPU 短程 PASS 保持为历史技术证据，不将其误记为此次新增 workflow 实测。详见 `Verification_Evidence/C08_Preparation_CPU/pytest_phase_c.log`。


## 2026-11-27 — 方案 C：并行编码 + 单次编码（交付侧验证）

- 维护基准：221030 + C01–C07 Workflow/Notes + C08 正式准备包 + 云端 Shell；不改 B0614 冻结 release、Base 权重、词表、正式 YAML 策略及训练算法。
- 默认 `--encode-batch-size 1024 --num-threads 8`；批大小指原始 JSONL 行数，不是训练 batch。tiktoken 内置线程，主 Python 进程仍串行解析、规范化、去重、划分、写入；没有多进程，也没有共享 seen 锁。全局精确去重集合仍随有效样本增长。
- `post02` 复用同一模板拼装逻辑；`post03` 抽出共享写入及 manifest 生成；正式 Workflow 使用批量编码结果直接发布。仅增加审计报告 `encoding` 字段，原 sft_v1、模板版本、数据划分、Mask、二进制布局均保持。
- 交付侧小语料：旧版真实源码与新版逐字节比较，14 个非审计报告文件完全一致，原审计字段相同；测试 Dataset SHA256 `b6bf8e1adbe4f374f4cd72f6a71884427d5a40e8258bdf589831fb9fc23ffb62`（合成语料，不是正式数据）。不同批大小/线程数一致，测试替身确认每条合法消息正文只提交一次，编码异常不发布半成品。
- CPU `Test/test_phase_C`：17 passed, 3 skipped in 8.86s；3 项均缺 tiktoken（含新增真实 BPE batch 对照）；用户锁定环境预期 20 passed，尚未实测。Shell `bash -n` 与 Python 语法检查通过。未实测正式语料吞吐、真实 tiktoken 或云端新流程；不承诺加速倍数。
- 云端 `ENCODE_BATCH_SIZE=1024 NUM_THREADS=8 bash prepare_exp001_sft_cloud.sh`。可调为 16 线程，但未做性能搜索。`prepare`/`check` 及人工授权保留，不自动训练。
- 迁移：若旧版准备仍在执行，不要并发运行同一输出路径；若数据已完成，优先复用经验证的 Dataset。源码身份变化导致旧 Training Plan 不能直接通过 check；若尚未开始正式训练，设置 `RUN=/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_SFT_formal_002` 并执行 Shell，它会复用已准备的数据并生成新 plan。若训练已启动，不修改正在执行任务的源码或配置，保留旧版继续恢复。没有删除或覆盖旧数据的操作。中断准备不提供分片断点续做，需重跑尚未发布的数据，已下载 raw 可以复用。

## 2026-11-27 — 云端正式准备 / 首 20 步 / 方案 C 应用决策（历史）

**状态：** `formal_001` 数据已发布；`check --reviewed` → `C08_READY_FOR_FIRST20`；正式训练已完成 **20/18262** 并保存 `checkpoint_step_20.pt`（Loss 2.800→2.537，稳态约 0.28 s/step）。方案 C 补丁已合并到维护源码并同步云端。

**决策（操作者确认后记录）：**

1. **不重做** `/root/rivermind-data/sft_datasets/exp001_minimind2_mini512_v001`；不因方案 C 另起一套数据替换当前 run。
2. **续训路径不变**：从 `checkpoint_step_20.pt` resume 至 18262；训练器未改，Dataset/模板版本未改。
3. **以后做数据**：新实验/新语料采用方案 C（`encode_batch` + 单次写入）；Chat/评估仍走同一 `TEMPLATE_VERSION`。若要归档“新流程准备身份”，另开 `formal_002`（可 `--reuse-prepared` 或全量重编码），与本 run 隔离。
4. 重做当前数据的预期耗时：raw 已在盘时约数分钟～10 分钟量级（旧流程约 7 分钟）；**当前无必要重做**。

## 2026-11-28 — EXP001 formal_001 正式训练完成（最新）

| 项目 | 实际结果（用户云端报告） |
|---|---|
| Base / 训练数据 | EXP001 MiniMind2 104.03M，继承 step10705；MiniMind2 sft_mini_512，train 1,168,743 / val 5,668 |
| 正式配置 | BF16 AMP / native DDP / compile / deterministic；FP32 梯度通信；AdamW，LR 5e-5；global batch 64（2×16×2） |
| 运行 | 2×RTX4090 48GB；首20步后同一 run 严格 resume，18262/18262；进程退出，双卡空闲 |
| 最终训练期间指标 | Train Loss ≈2.04；Val Loss ≈1.96；PPL ≈7.07 |
| 续训耗时 | step20 → step18262 约74分钟（不含此前准备/首20步） |
| 数据策略 | 未重做 formal_001；方案 C 供以后新数据准备 |

最终权重：`/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_SFT_formal_001/checkpoints/checkpoint_step_18262.pt`；SHA256 `18c2137e78a40b1c81329bd8fb60d0143208b08eabe60e781fc326369b9af38b`（归档凭证所载，未重新读取权重）。另有17500/18000，暂保留。训练指标为近似用户报告值，不能代替 C09 全量 FP32 Assistant NLL/PPL。

### 本地备份与外部备份状态

- 用户终端 `SFT_BACKUP_PASS`：`/root/rivermind-data/backups/EXP001_SFT_20261128T024734Z`，最终权重、Tokenizer、metrics、YAML、plan、readiness 六项均 OK；同一持久磁盘副本。
- `Verification_Evidence/C08_EXP001_SFT_Final_Backup/c08_sft_final_backup_receipt.json`：`EXP001_SFT_FINAL_BACKUP_LOCAL_ARCHIVE_PASS_QUARK_PENDING`，最终 TAR `/root/rivermind-data/EXP001_SFT_formal_001_final_backup.tar`，1,249,361,920 bytes，SHA256 `46ca8b54b3bbdfb9151cf33593672731ab607dac1a50fbe4a3fbdec8a335e4ac`，9项内容含数据 manifest/audit/_SUCCESS、权重和训练资产。111133.zip 只含凭证，不包含本机最终 TAR 或其独立校验文件。
- 增量备份脚本已经恢复 OpenList 连接，旧冻结333项及 Base 归档 PASS（复用历史回读）；最新输出为扫描 `llm_experiments`，尚无新增资产上传/回验完成证据。原始 SFT TAR 在 BASE 根目录，并非增量脚本递归范围内的单独对象；增量目录中的组成文件和恢复清单需核实，若要保留精确 TAR 原字节则另外备份该 TAR 和校验文件。
- 训练结束后采用“冻结版本而非工作目录”：先完成夸克回验，核对 Training Plan 的 `source_sha256`，保留历史源码归档，才同步原项目目录。当前维护源码含 Step07 变化；不能把它当作历史 C08 训练版本。

**C08 训练阶段结束，不重新训练或重新准备数据。** 下一步参见 [C09](C09_sft_evaluation.md)。

合并入库记录：Commit `14ac456`（`14ac4568e96a7cd2f68ad0fa6f0598fd4b874010`）；打包 `LLM_From_Scratch_to_Chat_20261128_111133.zip`（SHA256 `83c11490a3a4f1c00de480ebadda539442c6d55a1f43167401da15e83c2d9c14`）。笔记、Phase D C-Lite 与 C08 完成状态已入库；不含 1.2G SFT 最终备份 tar；不等于夸克增量备份 PASS、C09.02/D06 质量验收通过。
