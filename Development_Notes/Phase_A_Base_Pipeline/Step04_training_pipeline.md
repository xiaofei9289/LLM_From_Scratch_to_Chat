# Step04 — Training Pipeline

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


## 2026-11-30 — Stage04 最终本地技术验收
**状态：`STAGE04_LOCAL_PASS_GPU_PENDING`**

本节为 Stage04 最新技术验收结论，优先于下方历史候选状态。
历史正式实验及其冻结验收记录保持不变。

### 最终实施

- Stage04 Unified Minimal Refactor v2（A–J）。
- DDP Only：移除 DeviceMesh 和三维并行规划。
- Pretraining/SFT 共享 BaseTrainer 及训练基础设施。
- 保留各自 Loss 语义和优化器算法。
- Rank 0 故障注入测试适配完成。
- 恢复三个历史 YAML 的 use_manifest: false；
  Config Loader 仅接受并移除该废弃字段，不恢复旧功能。
- 三个 Evaluation Profile 原始身份保持不变。
- 不新增依赖，不改变模型架构或训练超参数。

### MacBook 最终验收

| 项目 | 结果 |
|---|---|
| Phase A/B/C | 413 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段合计 | 513 passed, 0 failed, 2 skipped |
| 历史配置专项 | 17/17 PASS（已包含在全量测试中） |
| 跨版本 CPU Checkpoint | 6/6 EXACT PASS |
| 真实语料预训练 | 10/10 PASS |
| 最终源码身份 | 38/38 PASS |
| 意外源码变更 | 0 |

Python 3.12.13；PyTorch 2.15.0。
Training、Evaluation、Serving 三套独立虚拟环境验收。

### 验收边界

- MacBook 本地技术验收通过。
- Git Commit 和源码快照冻结待完成。
- 云端 CUDA/NCCL 及历史正式 Base/SFT 权重兼容性待验收。
- CPU 小模型跨版本结果不替代真实多 GPU 验证。
- EXP001 历史正式结果不变。
- 不构成 EXP002/EXP003 正式训练授权。

证据目录：`Verification_Evidence/Stage04/`。

### 真实 WikiText 语料验收

- Dataset：`outputs/verification/step02/v20261130`
- Tokenizer SHA256：
  `cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e`
- CPU FP32，139584 参数，词表 1024，上下文 128。
- Effective Batch 8，1024 tokens/step。
- 200/200 steps，累计 204800 tokens。
- Validation Loss：6.932615 → 4.797224。
- Validation PPL：1025.171641 → 121.173536。
- 四个 Checkpoint 全部成功重新加载。
- 原始 Dataset 与 Tokenizer 指纹保持不变。
- Workflow 10/10 PASS，耗时 5.00s。

最终验证权重：
`outputs/verification/step04/v20261130112144/checkpoint_step_200.pt`

SHA256：
`b49460bcb120d3d0a1cee648612bddb77c12899e4effd75eb8a8127583278e53`

模型权重不纳入 Git；仅归档验收日志与文件指纹。

---


> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 验收日期：2026-11-25。核心源码基线为 `LLM_From_Scratch_to_Chat_20261125_142809.zip`，叠加 `pipeline05_checkpoint.py` 的 CUDA RNG 初始化顺序修复；验收依据为 Windows 实际运行日志、扩展测试和三个专项 Workflow，以及 `verification_artifacts_20261125_150620.zip` 的独立产物核验。Git Commit ID：`6ee7063`。模块实现顺序按依赖关系整理，不代表真实 Git 提交顺序。

## 1. 阶段目标与职责边界

Step03 已验证 GPT 的 Forward、Backward 和 KV Cache。Step04 将 Step02 的 Training Batch 与 Step03 的 GPT 连接起来，执行参数更新、学习率调度、周期评估和 Checkpoint 保存，得到可用于 Step05 的 Base Model。

- 输入：已发布的 Dataset、对应 Tokenizer、Model Config、Training Config；可选 Resume Checkpoint。
- 输出：更新后的模型权重、Training Loss、Gradient Norm、Learning Rate、Validation Loss / PPL、含训练状态的 Checkpoint。
- 核心训练组件可以使用人工 Tensor 独立验证；正式预训练入口负责校验真实上游产物。
- 不负责 Sampling、文本生成、对话能力训练、SFT 或 RL；这些并非本阶段验收目标。

## 2. 整体设计与文件组织

```mermaid
flowchart TD
    A[Step01 Tokenizer] --> P[Pretraining Entry: 校验词表及指纹]
    B[Step02 Published Dataset] --> P
    C[Model Config + Training Config] --> P
    P --> D[构建 Cyclic Train Loader / Finite Val Loader]
    P --> M[Step03 GPT 初始化]
    M --> O[Muon + AdamW]
    D --> T[Trainer]
    M --> T
    O --> T
    R[可选 Resume Checkpoint] --> T
    T --> Z[Zero Grad]
    Z --> F[Forward + Cross Entropy]
    F --> G[Scaled Loss Backward / Accumulation]
    G --> H[Gradient Clipping]
    H --> L[按 Global Step 更新 LR]
    L --> U[Optimizer Step]
    U --> S[Global Step 加一]
    S --> E[按间隔 Evaluation]
    E --> K[按间隔 Checkpoint]
    K --> Q{达到 max_steps?}
    Q -->|否| Z
    Q -->|是| I[Base Model Checkpoint / Step05]
```

| 模块 | 职责 |
|---|---|
| `pipeline01_configure.py` | TrainingConfig 与训练参数约束 |
| `pipeline02_loss.py` | Cross-Entropy Loss |
| `pipeline03_optimizer.py` | 参数分组及 Muon / AdamW 构建 |
| `pipeline04_scheduler.py` | 无状态 Linear Warmup + Cosine Decay |
| `pipeline05_checkpoint.py` | 原子保存、配置与数据身份检查、RNG 状态恢复 |
| `pipeline06_evaluator.py` | Validation Loss / PPL |
| `pipeline07_trainer.py` | 单步更新、完整训练循环、恢复数据位置 |
| `pipeline08_pretrain.py` | 组装全部组件并运行预训练 |

## 3. 核心设计逻辑

### 3.1 Training Config 与真实训练入口

`TrainingConfig` 管理 Micro Batch、梯度累积、训练总步数、梯度裁剪、AdamW/Muon 学习率、动量、Weight Decay、Warmup、最小学习率比例、设备、精度、随机种子以及评估/保存间隔。Phase A 冻结时仅支持 FP32；Phase B 的 BF16 AMP 扩展见 [B06](../Phase_B_Base_Model_Scaling/B06_training_configuration.md)。

`run_pretraining()` 固定 Dataset 的绝对路径，检查 `_SUCCESS`，一次读取 Tokenizer 文件获得词表大小及 SHA-256，核对 train/val 元数据中的身份。随后设置随机种子，构建 DataLoader、计算 Dataset 指纹、初始化 GPT、优化器和 Trainer，必要时加载 Checkpoint，最后调用 `trainer.train()`。

Dataset 指纹包含 train 及实际参与评估的 val 的 token 文件、offsets、metadata、Document/Sample/Shuffle Index 与 index metadata；文件名和长度也参与哈希。版本目录按 Step02 约定不可变；哈希不是针对任意并发外部篡改的文件锁。

### 3.2 Loss、梯度累积与裁剪

输入 X、Y 均为 `[B,T]`，模型输出 `[B,T,V]`，将 Logits 与 Labels 展平，使用 PyTorch Cross-Entropy（支持 ignore_index）。Backward 计算参数梯度，不直接更新参数。

单次 Optimizer Step：

1. `model.train()`，`model.zero_grad(set_to_none=True)`。
2. 重复读取 `gradient_accumulation_steps` 个 Micro Batch。
3. Forward → Loss → `(loss / accumulation_steps).backward()`。
4. `clip_grad_norm_` 对累积梯度执行全局范数裁剪，并拒绝非有限梯度。
5. 用当前 Global Step 计算两个优化器的学习率。
6. 调用 AdamW 和 Muon 的 `step()`，完成一次模型参数更新。
7. Global Step 加一，返回训练指标。

等长且有效 Token 数相同的 Micro Batch 中，梯度累积近似等价于直接使用更大的 Batch；如果不同 Micro Batch 的有效 Token 数不等，简单平均各 Batch Loss 并不等价于全局按有效 Token 加权。当前正式预训练数据为固定长度，无 Padding 的 next-token 样本。

### 3.3 Optimizer 与 Scheduler

Muon 管理 Transformer Blocks 中 Linear 的权重；其余二维及以上参数（如 Embedding、独立 LM Head）交给 AdamW decay group，低维参数进入 AdamW no-decay group。跳过被冻结参数；共享权重按参数对象去重。Muon 使用 PyTorch 原生实现，`adjust_lr_fn="match_rms_adamw"`。日志中的 Muon LR 为参数组的基础学习率，并非每个矩阵内部调整后的有效更新尺度。

Scheduler 为无状态函数：依据已经完成的 Global Step 计算本次更新序号（从 1 开始），先 Linear Warmup，再 Cosine Decay 到 `min_lr_ratio`。两个优化器共享调度乘数但各自拥有基础 LR。恢复原计划时不需要独立的 Scheduler State；严格续训时不得随意修改 max_steps、warmup 或基础学习率。

### 3.4 Evaluator

评估时使用 eval 模式及禁用梯度，按有效 Token 数汇总交叉熵，得到 `val_loss`，`PPL = exp(val_loss)`。验证 DataLoader 有限且 `drop_last=False`，可通过 `eval_batches` 限制评估范围。比较多个 Checkpoint 时应保持验证集、Tokenizer 和评估范围不变。

### 3.5 Checkpoint 与严格恢复

Checkpoint 保存字段：

| 字段 | 意义 |
|---|---|
| `model` | Model state_dict |
| `optimizers` | AdamW、Muon state_dict |
| `global_step` | 已完成的 Optimizer Steps |
| `data_schedule` | 当前为 infinite_cyclic_v1 |
| `model_config` | 重建 GPT 所需配置 |
| `training_config` | 原训练计划 |
| `tokenizer_sha256` | 词表身份 |
| `dataset_sha256` | 数据及索引身份 |
| `rng_state` | Python、NumPy、PyTorch CPU、CUDA RNG |

保存先写 `.pt.tmp`，完成后替换目标 `.pt`；加载采用 `torch.load(..., map_location="cpu", weights_only=True)`。校验模型配置、数据身份、调度策略与影响训练的关键配置后恢复权重、优化器及 RNG。旧 Checkpoint 缺少身份或随机状态时有兼容处理，但不能保证严格续训。

Infinite Cyclic Batch Sampler 从 `global_step * gradient_accumulation_steps * micro_batch_size` 恢复逻辑位置，不依赖可能已预取的数据游标。普通有限 Loader 的旧恢复路径仍保留，不能将循环采样专项的精确复现结论自动推广到所有有限 Loader。

### 3.6 实际发现并修复的 RNG 问题

首次跨进程测试 CPU 7/9、CUDA 9/9，合计 16/18。模型权重、实际采样顺序和每一步指标完全一致，但 CPU 进程的恢复 RNG 及最终 Optimizer/RNG 组合检查失败。

原保存策略在 CUDA 可用时即记录所有 CUDA RNG，即使模型在 CPU。原因判断为 CUDA 延迟初始化时，排队的 seed 设置可能覆盖恢复的 CUDA RNG；修复后的验收结果支持该判断，但修复前未逐项输出失败的 RNG 分量，因此不将具体内部调用顺序当作已直接观测的事实。

修复 `pipeline05_checkpoint.py` 的 `restore_rng_state()`：若存在 CUDA 状态且 CUDA 可用，先检查设备数并执行 `torch.cuda.init()`，再恢复 Python、NumPy、CPU 和 CUDA RNG。Checkpoint 格式不变。同步扩展 `workflow02_verify_resume.py` 的分项诊断；没有跳过失败项或放宽精确相等要求。

修复后 33/33 自动化回归、CPU 9/9 独立复验、CPU+CUDA 18/18 完整复验均通过。

## 4. 阶段验收与实际运行

环境：Windows，Python 3.12.13，pytest 9.2.0，PyTorch 2.15.0+cu132，NVIDIA GeForce RTX 3060 Ti。以下时间均为用户本机 Workflow 日志。

### 4.1 Readiness Verification

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 4
```

环境 21/21，模块导入 34/34（上游 26、Step04 新增 8），总计 55/55。

### 4.2 / 4.3 Automated Tests

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step04_training.py -v
```

| 测试范围 | 用例数 |
|---|---:|
| 基础：Loss/Scheduler、参数更新/Evaluation、Overfit、Checkpoint Resume | 4 |
| Training Config | 6 |
| Loss 参考计算、Ignore Index | 1 |
| Scheduler | 3 |
| Optimizer 参数分组 | 2 |
| 梯度累积、裁剪及清零 | 2 |
| Evaluator | 2 |
| RNG State | 1 |
| Checkpoint 内容与 Optimizer State | 1 |
| Checkpoint 不匹配拒绝 | 7 |
| Dataset/Tokenizer 指纹 | 2 |
| 未发布 Dataset 拒绝 | 1 |
| Training Loop / Checkpoint 间隔 | 1 |
| 总计 | 33 |

初次 33/33（3.31s）；RNG 修复后回归 33/33（3.21s）。

### 4.4 Overfit Verification

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step04_training.workflow01_verify_overfit
```

5 个固定人工样本，vocab=16，context=4，模型 2,608 参数；Micro Batch=2，Accumulation=2，40 次更新，AdamW/Muon LR=0.01，seed=42，FP32。训练与评估使用同一数据，仅验证学习能力。

| 指标 | CPU | CUDA |
|---|---:|---:|
| 初始 Loss | 2.795848 | 2.795848 |
| 最终 Loss | 0.858264 | 0.858206 |
| Loss 降幅 | 69.30% | 69.30% |
| 最终 PPL | 2.359061 | 2.358925 |
| 同数据预测准确率（诊断） | 95% | 95% |

每个设备四项检查：指标有限、完成40步、权重改变、Loss 下降超过50%。合计 8/8，2.09s。

### 4.5 Strict Resume Training Verification

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step04_training.workflow02_verify_resume --device cpu
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step04_training.workflow02_verify_resume
```

连续训练 12 步 vs. 第6步保存并退出、独立进程恢复至第12步；两者采用相同12步训练计划，初始 seed=42，恢复进程故意以不同 seed 初始化。单设备 FP32、确定性计算、人工固定数据，num_workers=0。

- 恢复 Global Step=6，逻辑采样位置=24，首个恢复更新读取 Sample IDs `[4,0,1,2]`。
- CPU 与 CUDA 分别比较同设备内的连续/恢复任务；两者均在12步上指标精确相等。
- 最终模型参数最大绝对误差 CPU=0、CUDA=0；Optimizer 和全部 RNG 状态 MATCH。
- 修复后 CPU 独立复验 9/9，8.40s；完整复验 18/18，18.46s。

严格相等结论限于本次测试条件，不代表跨硬件、非确定性算子、混合精度或分布式训练均可复现。

### 4.6 Real Corpus Pretraining Verification

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step04_training.workflow03_verify_pretraining --version 2
```

#### 真实语料与配置

- WikiText-2；Tokenizer：`outputs/verification/step01/tokenizer.json`。
- Dataset：`outputs/verification/step02/v002`，Train 1,000 docs / 183,024 tokens / 1,429 samples；Val 100 docs / 18,809 tokens / 146 samples。
- GPT：vocab=1024，context=128，d_model=64，n_layers=2，n_heads=4，n_kv_heads=2，d_ff=128，SwiGLU，Weight Tying；残差缩放及 Embedding Residual 关闭；139,584 参数。

| Training Config | 值 |
|---|---|
| micro_batch_size / gradient_accumulation_steps | 4 / 2 |
| effective_batch_size | 8 |
| max_steps / warmup_steps | 200 / 10 |
| learning_rate / muon_learning_rate | 0.003 / 0.003 |
| min_lr_ratio / grad_clip | 0.1 / 1.0 |
| muon_momentum / weight_decay | 0.95 / 0.1 |
| AdamW betas | (0.9, 0.95) |
| eval_interval / checkpoint_interval | 50 / 50 |
| eval_batches | 37（覆盖 146 个样本，末 Batch 保留） |
| log_interval | 20 |
| seed / precision / device | 42 / fp32 / cuda |

每步训练 1,024 个 Token 位置，共 204,800 个（含循环复用，非独立语料 Token 数）；累计读取 1,600 个样本，超过 1,429 个样本的一轮。

#### 实际评估

| Global Step | Validation Loss | PPL |
|---:|---:|---:|
| 0 | 6.932615 | 1025.171775 |
| 50 | 5.597799 | 269.831907 |
| 100 | 5.065868 | 158.518023 |
| 150 | 4.870831 | 130.429305 |
| 200 | 4.797223 | 121.173410 |

Validation Loss 下降约 30.80%，PPL 下降约 88.18%。记录的训练 Loss 从 Step1 的 6.9312 下降至 Step200 的 4.7183，期间有 Batch 波动；记录的 Gradient Norm 有限。初始 Loss 接近 ln(1024)，与随机初始化预期相符。独立验证集的改善提供初步泛化证据，但不代表模型已具有高质量文本生成或对话能力。

#### 十项检查

| 项目 | 结果 |
|---|---|
| Tokenizer 身份及词表大小 | PASS |
| Dataset 发布及两份 Tokenizer 指纹 | PASS |
| Train/Val 数据规模 | PASS |
| 初始评估指标有限 | PASS |
| Checkpoint 发布且无临时文件 | PASS |
| Checkpoint 步数、配置、指纹及调度策略 | PASS |
| Optimizer State 与 RNG State | PASS |
| 权重有限且最终参数改变 | PASS |
| 评估指标有限且最终 Loss 下降 | PASS |
| 上游产物指纹不变 | PASS |

实际汇总：10/10 PASSED，5.30s（整个 Workflow 耗时，不是纯训练吞吐量）。

## 5. 真实产物及独立核验

产物 ZIP：`verification_artifacts_20261125_150620.zip`，包含 Step00 下载的 Parquet、Step01 Tokenizer、Step02 已发布 Dataset、Step04 v002 的 4 个 Checkpoint 和 validation.csv。

```text
outputs/verification/step04/v002/
    checkpoint_step_50.pt
    checkpoint_step_100.pt
    checkpoint_step_150.pt
    checkpoint_step_200.pt
    validation.csv
```

对上传 ZIP 实际进行以下独立检查（PyTorch 2.10.0 CPU）：

- 四个 Checkpoint 均能通过 `weights_only=True` 反序列化，并用 Step03 GPT `load_state_dict(strict=True)` 加载。
- 四个 Global Step 与文件名一致；Model Config、Training Config、Dataset/Tokenizer 指纹一致。
- 每个 Checkpoint 含 21 个模型 state_dict 条目（含共享权重对应的两个键），全部有限；模型实际参数量 139,584。
- 每个 Checkpoint 含 AdamW 6 个、Muon 14 个参数状态条目，及 Python/NumPy/CPU/CUDA RNG 状态；CUDA RNG 列表长度为1。
- 重新计算 Tokenizer 字节 SHA-256，与 train/val metadata 及四个 Checkpoint 一致：

  `cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e`

- 按项目 `dataset_fingerprint(include_validation=True)` 算法对 ZIP 内 train/val 数据及索引字节重新计算 SHA-256，与四个 Checkpoint 一致：

  `acba9e802989bcff94dae0053dee810f3b5efb19715a6055c033b44619f7aaf1`

- `validation.csv` 五行指标与本地日志一致（显示精度内）。

此处独立核验属于产物结构、内容及身份检查，没有重新执行 CUDA 训练或重新测量验证 Loss；实际训练质量指标来自用户提供的运行日志和 CSV。Checkpoint 中包含原 Windows 路径，跨机器加载时需明确提供当前可用的 Tokenizer 路径，而非直接依赖已保存路径。

## 6. 复验文件与阶段性结论

```text
Step04_training_pipeline/pipeline05_checkpoint.py  # RNG 修复版
Test/test_phase_A/test_step04_training.py                       # 33 项测试
Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py
Workflows/Phase_A_Base_Pipeline/step04_training/workflow01_verify_overfit.py
Workflows/Phase_A_Base_Pipeline/step04_training/workflow02_verify_resume.py
Workflows/Phase_A_Base_Pipeline/step04_training/workflow03_verify_pretraining.py
Development_Notes/Phase_A_Base_Pipeline/Step04_training_pipeline.md
```

| 阶段 | 通过数量 |
|---|---:|
| Readiness | 55/55 |
| 基础与扩展 Automated Tests | 33/33 |
| Overfit | 8/8 |
| Strict Resume | 18/18 |
| Real Corpus Pretraining | 10/10 |
| 合计 | 124/124 |

不重复计入 CPU 单独复验或自动化回归；独立 ZIP 核验也不额外增加既定检查数。

**验收状态：PASSED。** 归档 Commit：`6ee7063`。当前覆盖范围内冻结 Step04 核心实现（含 RNG 修复）。继续保留原始 Checkpoint 和配套 Tokenizer/Dataset，不覆盖 `v002`，正式进入 Step05。

尚未验证的范围：大规模训练稳定性、混合精度、多 GPU/分布式训练、非确定性算子的严格恢复、长期收敛、生成质量及推理性能。200步训练是功能验收，不是最终模型训练目标。由于严格续训绑定原 max_steps=200 和调度计划，若从 Step200 继续训练，应设计新的 Continued Pretraining 计划，而不是直接修改 max_steps 后宣称严格 Resume。

Step05 的真实推理验收应使用 `outputs/verification/step04/v002/checkpoint_step_200.pt` 及原 Tokenizer，必要时比较 Step50/100/150/200 的生成结果；先完成 Step05 Readiness 和独立自动化测试，再进行真实 Checkpoint 加载、Sampling、Generation、Streaming、Batch Generation 的功能验证。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

Seed 固定随机序列；Checkpoint 恢复训练状态；底层 GPU 算法还需确定性约束。真实 EXP001 两次连续训练普通 BF16 模式也有差异，确定性诊断通过。`TrainingConfig.deterministic` 默认 False，由 Runtime 在 Device/DDP 初始化之前调用 PyTorch；严格续训专项使用同一入口。原训练算法不变。详见 [B06.14](../Phase_B_Base_Model_Scaling/B06_Training_System/B06_14_training_reproducibility.md)。


## 2026-11-30 — Stage04 Unified Minimal Refactor（实施候选）

- 唯一输入：`LLM_From_Scratch_to_Chat_20261130_085431.zip`，SHA256 `d7e69d65d90a606df9abaf8af7ab1ec6f3e3175650e0626d109c3dc6be933eb8`，Commit `04ea9ba3fc44c62ff61f88d7824609b1090f9245`，Tree `dcc35355e1e01793e45404e4d0fec5ac11b58f14`。
- A：TrainingConfig 有限数值、类型与 RNG seed 校验；Scheduler 拒绝非法 step；保持原配置字段与 LR 公式。
- B：DDP Only；移除 DeviceMesh、三维坐标、TP/PP/FSDP/ZeRO 规划；默认 Process Group，CPU Gloo / CUDA NCCL。旧 YAML 仅接受 DDP/TP=PP=1；旧 Resolved Config 和 Checkpoint topology 序列化字段保留。Global batch 仍由 micro batch × accumulation × world size 决定。
- C：新增 `pipeline07_base_trainer.py`；共享 DDP/AMP、batch、no_sync、optimizer 更新、Rank 0 异常传播、Checkpoint 与 train loop 调度。Pretraining mean 与 SFT global supervised token mean 的计算顺序、归一化、优化器算法和公开入口保留。
- D：Checkpoint 基础步数、optimizer 名称/组结构、模型 keys/shape、RNG 基础校验先于状态加载；保留 legacy 格式及缺信息警告。不是任意损坏 payload 的事务回滚；历史正式权重仍须独立验证。
- E：Monitor 复用 session metrics 构造；保留 CSV 字段、WandB 可选、日志截断、RNG 隔离及跨 Rank MAX 聚合。
- F：实验入口、相关 Workflow、跨阶段 SFT 与测试适配；`workflow00_verify_parallel_mesh` 替换为 `workflow00_verify_ddp_runtime`。Step04 真实语料 Workflow 可显式指定 Dataset、Tokenizer 与 SHA256。
- 不新增必装依赖；不修改 Stage00–03 核心模型、三组正式 YAML、历史归档、权重或验收证据；不启动正式训练。
- 状态：`STAGE04_PATCH_CANDIDATE_READY_MACOS_ACCEPTANCE_PENDING`。容器验证详情以替换包 VALIDATION_REPORT 为准；MacBook 锁定环境、真实语料、CUDA/NCCL、正式历史权重待验收。


## 2026-11-30 — Stage04 Unified Minimal Refactor v2（Infrastructure Simplification）

- G：统一 `list_checkpoints()` 与 `validate_training_output()`；按标准十进制 step 数值排序；拒绝非标准名称、符号链接等歧义输出条目；保留 Retention 对非标准条目的不删除行为。直接 Pretraining 允许恢复到空输出目录，SFT 与 Experiment Runner 仍须从原目录最新权重恢复。
- H：Runtime 提供共享 `set_seed()`、`run_on_main()`；保留原 Pretrain seed 导入路径与 BaseTrainer 方法；提前执行输出保护；SFT 仍独立处理父权重继承、任务身份和监督 Loss。单设备 SFT 保留原始异常类型，多 Rank 广播 RuntimeError。
- I：共享 `preserve_rng_state()`，异常时也恢复 RNG；Monitor CSV/WandB 字段与日志协议不变。
- J：原 085431 与 v2 CPU 合成 Pretraining/SFT 双向恢复及连续训练完整状态 6/6 精确一致；核心专项 198 passed / 4 skipped，另行 SFT 入口 1 passed。实际日志以交付包为准。
- 本轮不拆分新生产模块，不改变 Checkpoint/Dataset/Tokenizer 身份算法、优化器数学、正式 YAML 或依赖。保留有限 DataLoader 和 Legacy Checkpoint 路径。
- 容器全量 A/B/C 因缺 tiktoken 收集失败；D/E/F 候选与原始基准均 84 passed / 13 failed / 3 skipped，失败集合一致（Evaluation 配置身份问题），不得标为通过。MacBook 真实语料及 GPU/历史权重仍待验收。
- 状态：`STAGE04_V2_PATCH_CANDIDATE_READY_MACOS_ACCEPTANCE_PENDING`；未在用户 MacBook 应用或提交。
