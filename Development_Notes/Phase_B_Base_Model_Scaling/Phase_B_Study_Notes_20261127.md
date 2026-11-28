# Phase B — Base Model Scaling 学习与实施笔记

> **2026-11-28 最新决策：D-Lite-V（可验证自动评估）**。取消人工评分、盲评及 LLM-as-a-Judge 作为模型质量分数或准入条件，历史证据不删除、不修改、不补造。训练配置冻结、资产核验、备份确认和明确操作授权不是质量评分，仍须保留。C09.02 已完成（Assistant NLL 1.9959423282 / PPL 7.3591344815）；B09 已完成自动 BPB 对照并保留旧原件。当前 C09/D06 正式入口使用 v2 100案例/120计划回答轮次；v1 24/29 仅历史，不再运行旧人工流程。Phase E 已交付 E01–E06 候选代码，真实依赖/数据冻结/参考权重/GPU 实测仍待验收。以最新 [评估实施说明](../Phase_E_Model_Evaluation/E00_overview.md) 与 [待验收清单](../Pending_Verification.md) 为准。以下原记录的人工质量门槛、24/29 执行命令和旧待办均为历史，不再作为当前准入条件。

**整理日期：2026-11-27 | 当前里程碑：EXP001 B08 完成，B09 自动化完成/G3待审**

本文将项目 B00–B09 的设计、实现、实测和前因后果串联为一份复习笔记。原整理依据如下（历史），本轮另加入201721基准与实际 B09 证据。依据原项目 `LLM_From_Scratch_to_Chat_20261127_130423.zip` 中 Phase B 笔记、三组 YAML，以及已应用于 MacBook 的 `B08_EXP001_Training_Start_Notes_Update.zip` 七份更新笔记和用户终端日志整理。后者的最新状态优先于旧文件中的候选方案、四卡计划及 No-Go 快照。本文不替换原逐阶段开发笔记，不修改源码。没有连接云端重新执行验收；原整理时最新可见正式训练状态仅 Step 10/10705；当前以文末实际结果为准。

## 0. Phase B 究竟解决什么问题？

Phase A 的任务是回答「如何从零实现一个 LLM」：语料 → Tokenizer → Dataset → GPT → 训练 → 推理。小规模测试和 tiny overfit 证明计算链路可以工作，但并不能证明真实语料、较大参数量、多卡及长程训练下仍能稳定获得有价值的 Base Model。

Phase B 的任务则是回答「如何用自己实现的系统完成真实的、可重复的、可比较的预训练实验」。因此不重写 GPT 的基本算法，而是设计正式实验、准备数据、规划资源、完善训练系统、通过实际技术验收、冻结运行配置、训练与评价模型。

```mermaid
flowchart TD
    A[Phase A: 已实现基础 LLM] --> B[B00 实验总体设计]
    B --> C[B01 能力目标和评价标准]
    B --> D[B02 资源与计算预算]
    B --> E[B03 语料来源与划分]
    E --> F[B04 自研 BPE 及冻结词表]
    F --> G[编码与 Dataset 构建]
    B --> H[B05 模型规模与结构配置]
    F --> H
    D --> I[B06 训练系统完善]
    H --> I
    G --> J[B07 真实数据及云端验收]
    I --> J
    J --> K{目标实验技术验收和独立备份通过?}
    K -->|否| L[定位问题并修复复验]
    L --> J
    K -->|是| M[人工冻结配置并授权]
    M --> N[B08 正式预训练]
    N --> O[最终 Checkpoint 与训练证据]
    O --> P[B09 独立质量评估和对照]
    P --> Q[本组实验总结与用户确认]
    Q --> R[下一组实验独立验收]
    R --> J
```

三组实验的数据准备已经共同完成；GPU 验收、授权、正式训练和评估则按 EXP001 → EXP002 → EXP003 顺序分别实施，不共享正式训练授权。图示是依赖关系，而非要求所有设计工作严格串行。

## 1. B00 — Overview：实验总体设计

### 1.1 为什么选择三组实验

以成熟开源 Base Model 作为参照，从较小中文模型到中型、较大英文模型，考察自研系统在不同规模、语料、上下文长度和资源条件下的训练能力、质量及成本。

| 实验 | 参考模型 | 自研可训练参数 | 主要语料方向 |
|---|---|---:|---|
| EXP001 | MiniMind2 Dense 104M | 104,030,976 | 中文为主 |
| EXP002 | sh-lee/nanochat-d12-base（185,597,952） | 184,830,720 | 英文 FineWeb-Edu |
| EXP003 | 经典 Nanochat d20（560,988,160） | 560,712,960 | 英文 FineWeb-Edu |

EXP001 首先验证整个正式实验闭环，EXP002/003 在确认前一组的结果及流程后再开展。三者独立随机初始化，绝不是依次从 104M 扩展权重至 185M 再至 561M。

### 1.2 实验定位与边界

采用 System-level Benchmark（系统级对照），不是严格复现参考模型，也不是严格的单变量 Scaling Laws 实验。保留自己的 BPE、GQA、SwiGLU、RoPE、QK Norm、Weight Tying、跨文档 Packing 以及 Muon+AdamW。参数量接近不等于架构、FLOPs、词表、训练量或数据顺序相同。必须记录差异，不能把质量差距直接归因于某个组件。

核心原则：自主实现基本原理，成熟工程能力优先调用已有库；先证明正确再优化速度；原始数据、冻结词表和 Dataset 版本不就地覆盖；实际运行必须可追溯。

## 2. B01 — Model Capability Target：定义什么叫训练成功

训练目标是 Base Model，即学习给定历史 Token 后下一个 Token 的概率分布，而不是直接得到 Chat Assistant。没有 SFT 的 Base Model 不应按指令遵循能力作为唯一评判标准。

| 指标层次 | 意义 | 边界 |
|---|---|---|
| Training Loss | 模型在训练 batch 上的预测误差 | 总体下降是学习信号，不代表泛化 |
| Validation Loss | 独立验证文本上的平均 token 预测误差 | 固定验证范围和计量口径 |
| PPL | exp(平均 token NLL) | 同一 tokenizer 下比较更有意义 |
| BPB | bits per byte，即按原始文本字节归一化的负对数似然 | 跨 tokenizer 时使用相同原始文本和统一边界规则 |
| Generation | 续写、连贯性、重复、语言能力 | 固定 prompt、采样规则和输出预算 |
| Task Benchmark | 统一任务、统一评分协议下的表现 | 避免污染和不公平的 prompt 差异 |
| Efficiency | 吞吐量、时间、显存、成本 | 硬件、精度、实际训练量必须一起报告 |

公式：PPL = exp(NLL_token_mean)。BPB = 总自然对数 NLL ÷ (ln(2) × 对应文本 UTF-8 字节数)。计算 BPB 要明确 BOS/EOS、上下文截断、可计分字节与 token 的对应关系，不能直接拿不同 tokenizer 的 PPL 排名。训练中的验证子集用于监控；B09 保留文本集用于最终比较。参考权重的准确版本、实际训练量和协议还需锁定。

## 3. B02 — Hardware & Compute Budget：为何需要资源规划

模型规模决定参数/梯度/优化器状态的基本占用；Context 与 micro batch 决定激活、Attention 和 logits 工作区；训练 token 数决定总计算量。三者共同决定硬件选择，而不是仅看 GPU 显存。

### 3.1 显存从哪里消耗

- FP32 参数和梯度分别约 4P bytes；Muon 和 AdamW 有不同持久状态。
- 本项目粗估参数、梯度、状态合计为 12P_M + 16P_A bytes（P_M、P_A 分别为 Muon、AdamW 管理的参数量）；不包括激活、临时张量、CUDA context、allocator 碎片等。
- LM Head logits 形状为 B×T×V。EXP002/003 词表为 65536、context 为 2048，不能照搬 EXP001 的 micro batch。
- 原生 DDP 每卡持有完整模型及优化器；两卡 48GB 不等于一张可自由使用的 96GB 显存。

### 3.2 Batch 与预算如何连接

```text
Global Batch = micro_batch × gradient_accumulation × DP
Tokens / Step = Global Batch × Context Length
Max Steps = ceil(Target Tokens / Tokens per Step)
Warmup Steps = floor(Max Steps × Warmup Ratio)
Effective Epochs ≈ Planned Tokens / Usable Train Tokens
```

例如 EXP001 两卡，每卡 micro=16，累积4次：Global Batch=128，Context=512，单次 optimizer step 处理 65536 tokens。10705 步共 701562880 tokens。这个数字是累计训练暴露量，不是独立语料大小。

可用 6ND 作为 Transformer 训练 FLOPs 的粗量级估算（N 为参数量、D 为累计训练 token），但注意 Attention、词表、模型结构及实际实现会影响误差。正式成本优先用目标硬件短程实测吞吐量估计：净训练时间 = 计划 tokens / 稳态 tokens/s；实际费用以完整运行及租用时间为准。

### 3.3 本项目实际硬件路线

早期使用本地 CPU/GPU、云端双 2080 Ti 做验证，并曾规划四卡方案。最终 EXP001 选定 Linux 双 RTX4090（每卡驱动报告 49140 MiB 的改装显存），28 vCPU、116 GB RAM、数据盘独立挂载、整机租金 4 元/h。PyTorch 2.15.0+cu132。此前每卡 28 GiB 读写测试通过，但不代表全部显存长期稳定已证明。MacBook 是唯一源码维护发布端，Linux 是正式 GPU 验收和训练端；Windows 已取消为必需验收门槛。EXP002/003 的正式硬件和运行参数仍需实测确定。

## 4. B03 — Corpus Selection：让模型学习什么

EXP001 使用 MiniMind2 相关 `pretrain_hq.jsonl`（中文短文本为主）；EXP002/003 使用 `karpathy/fineweb-edu-100b-shuffle` 相关 FineWeb-Edu 英文 Parquet 分片。后两组可复用原始分片与划分证据，但独立训练 tokenizer、编码数据和模型。

数据身份固定是后续一切实验的基础：明确仓库/revision、文件列表、大小、SHA256，再划分 Train、Validation、Calibration、Benchmark/Test；只用 Train 子集学习 BPE，不让保留评估文本参与训练。Calibration 用于选择词表候选，不是最终质量评估。正式冻结结果的精确全文重合检查通过（train/val、train/benchmark、val/benchmark 交叉重合均为0；val/benchmark 内部重复为0），训练内部重复按策略保留。精确哈希检查不等于语义、近似、子串及所有公开 Benchmark 的零污染；许可与参考历史版本仍应核实。

## 5. B04 — Tokenizer Design：先固定 Token 的含义，再训练 GPT

Tokenizer 学习切分规则而不是语言预测能力。自研 Python Byte-level BPE 学习 merges，tiktoken 用于编码与解码。使用相同字节基础、特殊 Token 约定，选择不同词表大小并以实际 Calibration 编码效率及 round-trip 结果验收。

| 指标 | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| 词表大小 | 6400 | 65536 | 65536 |
| 最终 BPE 训练字符数 | 10M | 20M | 20M |
| BPE 训练耗时（s） | 223.003 | 19.753 | 19.272 |
| Calibration bytes/token | 4.528151 | 4.870639 | 4.870190 |

以上是原验收报告记录，不能因语料和词表不同而直接解释为算法速度优劣。相同 vocab_size 也不代表同一个词表：同一 token ID 在不同 tokenizer 中可能意义不同。故保存实际 tokenizer JSON 及指纹；Dataset 和 Checkpoint 同时绑定 tokenizer 身份。更换 tokenizer 必须重新编码对应数据，不允许只替换 JSON 继续使用旧 token IDs。

```mermaid
flowchart LR
    A[Train 子集] --> B[Byte-level BPE]
    B --> C[词表与 Merge Rules]
    C --> D[Calibration 评估]
    D --> E[冻结 Tokenizer + SHA256]
    E --> F[Train/Val Encoding]
    E --> G[GPT vocab_size]
    E --> H[Checkpoint/Inference 身份校验]
```

## 6. B05 — Model Scaling：把实验目标变成可运行模型

复用 Phase A 的 GPT 和 YAML Loader，仅改变模型规模配置，不为三组实验分别维护三套模型实现。

| 配置 | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| Layers | 16 | 12 | 20 |
| Hidden Size | 768 | 768 | 1280 |
| Q Heads | 8 | 6 | 10 |
| KV Heads | 2 | 3 | 2 |
| Head Dim | 96 | 128 | 128 |
| FFN | 2048 | 4096 | 5184 |
| Vocab | 6400 | 65536 | 65536 |
| Context | 512 | 2048 | 2048 |
| MLP | SwiGLU | SwiGLU | SwiGLU |
| Weight Tying | True | True | True |
| 参数量 | 104,030,976 | 184,830,720 | 560,712,960 |

三组采用 GQA（不是只有1个 KV head 的 MQA），RoPE theta=10000，QK norm scale=1，RMSNorm eps=1e-5；可选 residual scaling 和 embedding residual 不开启。EXP002/003 FFN 是为自研结构匹配参考总参数量而定，不宣称参考模型所有 MLP 维度完全相同。

参数量公式（当前无 bias、共享词嵌入/LM Head、SwiGLU、无额外残差参数、QK Norm 无 affine）：

```text
P = V×D + L×(2D² + 2rD² + 3D×F) + (2L+1)×D
V = vocab, D = hidden, L = layers, F = FFN, r = KV_heads / Q_heads
```

Embedding 权重共享只算一次；RoPE buffer 非训练参数；Context 不直接增加当前模型可训练参数，却改变数据索引及激活成本。使用 meta device 和真实 `model.parameters()` 统计验收配置。

## 7. B06 — Training System：从单卡小模型到正式多卡训练

B06 的核心不是重写 GPT，而是让同一 GPT 在真实设备上高效、可恢复且可验证地运行。以下阶段编号沿用项目：B06.1–4、B06.10–14。TP/PP/FSDP 等高级并行未列为当前必做实现，预留拓扑不代表已实现这些功能。

### 7.1 B06.1 Parallel Runtime & DeviceMesh

`torchrun` 启动每卡一个进程；读取 WORLD_SIZE、RANK、LOCAL_RANK；绑定设备、初始化通信组（CUDA NCCL / CPU Gloo）、建立 DP 拓扑。`world_size = DP×TP×PP`。EXP001 为 (2,1,1)，两份完整模型。DeviceMesh 管理通信关系，不自动切分模型。

对应实现：`pipeline09_parallelism/parallel01_configure.py`、`parallel02_runtime.py`、`parallel03_data_parallel.py`；训练入口 `pipeline08_pretrain.py`。

### 7.2 B06.2 DP-aware Data Sampling

每个 rank 必须读取不同的样本，否则同步梯度也不能得到预期的全局有效 batch。原 `InfiniteCyclicBatchSampler` 采用统一顺序和 rank 偏移：全局位置 p、每卡 B、rank r 时，第 i 个索引 `(p+r*B+i)%N`；每次 micro step 后 p 增加 B×DP。循环避免固定尾部样本永远被 drop_last 遗漏，小数据边界仍可能重复。

例：两卡、micro=2，第一轮 Rank0=[0,1]、Rank1=[2,3]；第二轮 Rank0=[4,5]、Rank1=[6,7]。恢复时从完成的 global step 计算 `start_position=step×accum×micro×DP`，避免保存被 DataLoader 预取提前的游标。独立 Generator 避免 DataLoader 初始化消耗模型 RNG。前提是数据顺序、拓扑、batch 和读取语义保持不变。

### 7.3 B06.3 Native DDP

不同 GPU 的样本不同，所以局部梯度不同。DDP 同步梯度后各 rank 才能保持相同参数更新。前 A-1 次累积使用 `no_sync()`，最后一次 backward 正常触发梯度同步（可与反向计算重叠）；再裁剪、调整 LR、更新 Muon+AdamW、增加 global step。固定等长、全有效目标、各 rank 相同批量条件下，loss 除以 A 再执行 DDP 平均对应全局平均梯度，浮点计算顺序可能有差异。Rank0 负责评估和写盘。

```mermaid
flowchart TD
    A[每 Rank 完整 GPT/Optimizer] --> B[按 Rank 取得 Micro Batch]
    B --> C[Autocast Forward / CE Loss]
    C --> D[Loss / Accumulation]
    D --> E[Backward]
    E --> F{最后一次累积?}
    F -->|否: no_sync| B
    F -->|是| G[DDP 梯度同步完成]
    G --> H[Gradient Clipping]
    H --> I[按 Global Step 设置 LR]
    I --> J[Muon + AdamW Step]
    J --> K[Global Step + 1]
    K --> L[Monitor / Eval / Checkpoint 边界]
    L --> B
```

### 7.4 B06.3.1 BF16 AMP

FP32 是正确性基准；正式 EXP001 采用 BF16 autocast 以提高部分矩阵计算效率并减少激活内存。并不是整个模型 `.to(bfloat16)`：FP32 主权重、参数梯度及持久优化器状态保持高精度；autocast 依算子选择精度，RMSNorm/RoPE 内部仍保留高精度处理，Cross Entropy 采用 FP32 路径；默认 FP32 梯度通信、FP32 residual，不使用 GradScaler。BF16 指数范围与 FP32 相同但尾数精度较低，并非没有误差。

### 7.5 B06.3.2 Performance Optimization

将 `compile_model`、`flash_attention`、`native_gqa`、`fused_adamw`、`bf16_residual`、`gradient_as_bucket_view`、BF16 梯度通信等做成独立开关。先单项比较正确性及资源，再组合、复验并冻结。Benchmark 要区分 warmup、测量、真实数据 Pilot 和正式训练。EXP001 最终只选显式 `compile_model=true`，保持默认 SDPA 自动选择，不强制 Flash/GQA/fused AdamW；不声称所有开关都已通过正式 GPU 验收。未实现 Fused Linear CE/Activation Checkpointing 不列为已交付。

### 7.6 B06.4 Distributed Checkpoint & Strict Resume

仅恢复模型权重可以继续生成或启动新训练阶段，却不足以严格恢复原任务。Checkpoint 需保存模型、两个优化器、global step、训练/模型配置、Dataset/Tokenizer 身份、拓扑和各 rank RNG；调度和数据位置从 global step 重建。Rank0 原子写入临时文件后替换正式文件，所有 rank 接收保存结果。恢复时校验身份及计算策略，不改变原训练计划。

区别：Resume Training 是延续同一个任务；Continued Pretraining 是继承权重并启动新计划。后者不要求复现原任务未来轨迹。

### 7.7 B06.10 Distributed Optimizer Semantics

Block Linear 权重交给 Muon；其他参数（共享 embedding、norm 等）由 AdamW 管理。每个可训练参数仅归属一个优化器，权重共享不能重复更新。每个 global step 两个优化器按同一训练进度各更新一次。Scheduler 以 global step 无状态重建，各优化器自己的基础 LR。warmup 后按预定曲线衰减；grad clip 在同步后执行，监控记录裁剪前梯度范数。专项测试检查参数覆盖、LR、更新次数、梯度和完整 optimizer state，而非自研优化器底层算法。

### 7.8 B06.11 Training Monitoring

复用 Trainer/Evaluator 的指标，`pipeline10_monitor.py` 按 train/eval/summary 事件写 CSV。Rank0 写入，DDP 聚合时间与峰值显存用 max。训练吞吐 = 日志窗口的全局 token 数 / 最慢 rank 的窗口训练时间；并不直接包含外层评估及 checkpoint 开销。peak allocated/reserved 是本会话累计 allocator 峰值，不是当前 GPU 实时显存。WandB 是可选，不是正式训练必要依赖。恢复时同一 CSV 回滚至 checkpoint 步数后继续记录，不伪造历史曲线。

### 7.9 B06.12 Training Configuration & Workflow

YAML → Config Loader → Model/Training/Parallel Config + Token Budget → Experiment Runner → run_pretraining → resolved config/manifest → Trainer → CSV/Checkpoint。原模板的 `max_steps` / `warmup_steps` 留 null，由预算解析；Pilot 用独立显式步数，不改变正式预算。`workflow04_run_experiment.py` 统一入口将模型、数据、预算和身份绑定，避免每次手动拼命令产生不可比较结果。不引入 Lightning、Hydra 等额外训练框架。

### 7.10 B06.13 Final Hardening

收尾包括正整数配置校验、Rank0 异常传播、实验身份、tokenizer 快照、CSV 和恢复策略、Checkpoint 保留数、暂停。最近3份 checkpoint 保留策略只删除标准旧 checkpoint，在新文件保存成功后清理；重要里程碑需另存。原子保存仍需额外临时空间。SIGKILL、NCCL 或磁盘故障仍可能留下历史 RUNNING 状态，不能只凭状态文件判断。

### 7.11 B06.14 Training Reproducibility：为什么固定 Seed 还不够

真正的云端 GPU 验收发现普通 BF16/DDP 模式下，A 连续8步与 B 训练4步后恢复至8步不一致。进一步用 A2 独立连续8步作为对照：A/A2 也在第3步出现差异，输入 batch、RNG 和数据调度一致，因此不能将问题简单归因于 Checkpoint。浮点并行归约与原子累加顺序可能导致数值轨迹变化；并未定位唯一算子。

解决方法是在每个 rank 的 CUDA 初始化前统一调用 PyTorch 的确定性策略：

```python
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
torch.backends.cudnn.benchmark = False
torch.set_float32_matmul_precision('highest')
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True, warn_only=False)
```

`training.deterministic` 纳入 Runtime、Checkpoint、Manifest、Benchmark 和 Workflow11；默认 False，EXP001 正式候选 True。无外部追踪的 GPU 短程验收结果 strict_repeat=PASS、strict_resume=PASS；原容差 rtol=1e-4、atol=1e-5 不变。严格容差通过不是逐位相同，不外推到所有硬件和长程训练。启用确定性须新起进程，不能把普通模式的旧 checkpoint 当作严格等价恢复依据。

## 8. B07 — Data Preparation & Cloud Readiness

### 8.1 为什么先做 Pilot

单测验证单个模块；Workflow 验证模块连接；真实数据小规模 Pilot 验证端到端运行；正式规模的短 GPU Pilot 验证目标硬件、精度、显存、速度和恢复。只有这些通过才有依据冻结正式训练配置。合成数据 benchmark 与真实数据 pilot 的证据不可混用，短程通过也不代表最终模型质量。

B07-A 环境回归、真实小语料 Pilot 和正式数据准备已完成。正式数据处理包括固定语料身份、split、训练 tokenizer、编码 train/val、Memmap 与全局索引、审计、生成 _SUCCESS 及 accepted 报告。数据准备过程中实现过 DP01–05 优化及真实多分片验证，EXP003 使用并行 7×8 路径；Workflow10 可复用已验收 EXP001/002 并续跑 EXP003，不重复构建已经通过的产物。资料记录真实8分片 DP05 测试约4.09×，不是整个项目速度统一提升4.09×。

### 8.2 三组实际数据与计划训练量

| 指标 | EXP001 | EXP002 | EXP003 |
|---|---:|---:|---:|
| Train documents | 1,398,764 | 4,269,056 | 12,789,760 |
| Train tokens | 350,781,894 | 4,244,519,648 | 12,731,199,336 |
| Usable train tokens | 350,781,440 | 4,244,518,912 | 12,731,197,440 |
| Val documents | 7,254 | 47,700 | 47,700 |
| Val tokens | 1,809,181 | 47,470,115 | 47,460,676 |
| Global Batch | 128 | 256（候选） | 256（候选） |
| Tokens/step | 65,536 | 524,288（候选） | 524,288（候选） |
| 累计训练预算 | 701,562,880 | 3,711,959,040（候选） | 11,219,763,200（候选） |
| Steps | 10,705 | 7,080（候选） | 21,400（候选） |
| Warmup | 535 | 354（候选） | 1,070（候选） |
| 有效 epochs | 2.000 | 0.875（候选） | 0.881281（候选） |
| 正式数据验收 | PASS | PASS | PASS |

EXP001 约两遍可用语料；EXP002/003 候选训练量约20 tokens/parameter，不要求恰好一遍。后两组正式 GPU 运行配置尚未冻结。三组 Train tokens 合计约17.33B，包含共享原始文本、独立编码，不能称为全局去重语料规模。

### 8.3 B07-B：按实验独立进行云端验收

Workflow11 最终采用 Single-Experiment Readiness：每次明确选择一组，检查目标环境、源码/数据身份、真实 batch、DDP、BF16、性能及可复现性、生成候选 YAML 和报告；不自动给予正式授权。MacBook 发布、Linux 接收同一冻结源码。

EXP001 B06.14 技术验收：Benchmark 136716.63 tokens/s，479.356 ms/step；峰值 allocated 6.19 GiB、reserved 6.58 GiB；真实语料稳定 Pilot 144964.54 tokens/s。Pilot loss/PPL 不代表最终训练质量。GPU-only 状态 `GPU_PASS_BACKUP_REQUIRED` 当时仍是 No-Go，直到独立备份及人工授权通过。

### 8.4 独立数据备份：为什么不是简单复制

冻结清单 333 项、62,157,003,149 bytes（57.89 GiB），涵盖三组原始文件、split、tokenizer、Dataset、报告及标记。数据盘在释放实例后不保留，因而通过云端 OpenList → Quark 独立备份，不经过 MacBook 中转。

流程：逐文件校验 → 打包为 63 个 TAR 分卷（part000–062）+ inventory 和 archive manifest → 上传 → 流式下载并计算 SHA256 → 保存已验证进度 → 65/65 成功后生成归档凭证。名义上传+回验流量 115.78 GiB，未计重试或协议开销。原始数据不删除。

| 阶段 | 实测/结果 |
|---|---|
| 单路上传 | 首卷较慢，估算约1.35 MB/s |
| 4上传+2回验 | 有效吞吐4.35 MB/s，安全暂停后复用进度 |
| 8上传+2回验 | 阶段吞吐约4.72–4.85 MB/s，额外收益有限；6卷 ApiError |
| 故障收尾 | part049/050 完成，47/65、41.91 GiB 保留 |
| 恢复4上传+2回验 | Python Socket timeout 1800→3600s；六个失败分卷全部通过 |
| 最终验收 | 65/65、57.89 GiB；恢复轮有效吞吐4.31 MB/s；ARCHIVE_READBACK_PASS |

工程经验：增加并发不能突破共享带宽上限；8路使单任务时间逼近30分钟，多条 PUT 正好30m0s 结束。客户端超时和服务端限制均可能参与；降低并发与延长客户端超时同时实施，不能单独归因。安全暂停排空在途任务、校验后复用进度，优于强杀和从头上传。最后一轮吞吐并非整次平均值。

归档回验凭证已由操作者明确接受；不是 Workflow11 原生逐文件 unpacked 迁移凭证。尚未实测完整灾难恢复耗时。此备份仅覆盖冻结数据，不包含未来正式模型权重。

## 9. B08 — Formal Pretraining（设计及启动历史）

### 9.1 EXP001 最终冻结配置

| 项目 | 最终值 |
|---|---|
| 模型 | 自研104,030,976参数，从随机初始化开始 |
| 训练设备 | 2×RTX4090 48GB |
| Runtime | BF16 AMP + Native DDP + torch.compile + deterministic |
| Micro / Accum / DP | 16 / 4 / 2 |
| Global Batch / Context | 128 / 512 |
| Tokens per Step | 65536 |
| 总训练量 | 701562880 tokens，10705 steps |
| Seed | 42 |
| LR（Muon 和 AdamW） | 3e-4 |
| Warmup / min_lr_ratio | 535 steps / 0.1 |
| Log Interval | 10 steps |
| Evaluation | 每500步，固定最多50 batches，每batch16；末步也评估 |
| Checkpoint | 每1000步及末步，保留最近3份 |

预计最后保留 Step9000、10000、10705（实际以文件为准）。末步 checkpoint 才代表完整预算；运行内验证是固定子集，不是完整保留评估集。按真实 Pilot 144964.54 tokens/s 估计净训练约1.3443h（80.66分钟）、约5.38元，不含编译、验证、保存及实际租用等待。初期窗口 148564.04 tokens/s 不能当作完整运行平均速度。

### 9.2 正式门禁及启动证据

```text
PREPARED_NOT_AUTHORIZED
    → ARCHIVE_READBACK_PASS
    → AUTHORIZE: AUTHORIZED_BY_OPERATOR
    → START: Target runtime identity PASS
    → RUNNING
```

2026-11-27 已成功启动 EXP001。最新终端状态：PID35391 存活、Step10/10705（0.09%）、loss8.9185228348、tokens/s148564.0369、已处理655360 tokens、Latest checkpoint=(0,None)。尚未达到第一次评估/保存节点，不应填写最终训练结果。`preparation.json` 保留准备阶段历史状态，不代表授权失败；实际许可看 `authorization.json`。当前没有更新的实时数据，因此不声称目前仍停留 Step10 或已完成训练。

### 9.3 实际训练过程如何证明健康

有限且总体下降的 Training Loss + 固定验证子集 Loss/PPL 的合理趋势 + 正常梯度范数、LR、双卡参与、稳定吞吐、按计划保存 checkpoint，是健康信号而非质量保证。只看到 GPU 高利用率不能证明模型在有效学习。建议取首次验证500步、首次 checkpoint 1000步、中途3000/5000步及末步实际证据，不绘制虚构曲线。

云端只读监控：

```bash
cd /root/rivermind-data
PY=/root/rivermind-data/venvs/llm_from_scratch_to_chat/bin/python
"$PY" B08_EXP001.py status
# 另一终端：
tail -f /root/rivermind-data/b08_exp001/train_20261127T112406251638Z.log
# 再一终端（可选）：watch -n 2 nvidia-smi
```

真实曲线数据位于 `/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/training_metrics.csv`。在 MacBook 上可 scp 下载快照，不修改正在使用的训练环境。

```bash
scp -P 30171 root@hz01-ssh.gpuhome.cc:/root/rivermind-data/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/training_metrics.csv "$HOME/Downloads/EXP001_training_metrics.csv"
```

按 `event=train` 绘制 train_loss、grad_norm、adamw_lr、muon_lr、tokens_per_s；`event=eval` 绘制 val_loss、perplexity；峰值显存与时间按其记录口径分析。CSV 最后一行可能正在写入。遇 NaN/Inf、OOM、DDP 故障等先保存日志，确认进程及最新 checkpoint；不自动修改冻结配置。仅在真正中断且原进程退出后才运行同一工具的 `resume`；不要重新 start 覆盖现有 run。

### 9.4 训练完成后如何验收

要求 `training_status.json=COMPLETED`、manifest completed、最终10705步、701562880 tokens、最终 eval 与 checkpoint、有限指标、身份一致。再运行：

```bash
cd /root/rivermind-data
/root/rivermind-data/venvs/llm_from_scratch_to_chat/bin/python B08_EXP001.py collect
```

预期 `B08_TRAINING_ARTIFACTS_COLLECTED_B09_PENDING`；结果 `b08_exp001/results/B08_result.json`。工具收集轻量证据并对最终 checkpoint 原地计算哈希，不自动完成模型独立备份。必须另外持久化最终 checkpoint、tokenizer、resolved config、manifest、训练 CSV、日志、授权及备份证据。不要在产物另行安全保存之前释放云实例。

## 10. B09 — Evaluation & Benchmark（原计划；实测见文末）

先确认 B08 训练完整结束，再使用同一 tokenizer 加载最终 Base Model checkpoint，执行独立质量评估。

1. 训练过程：用真实 CSV 画 Loss、PPL、LR、梯度、吞吐及显存曲线，报告异常、最终指标和实际 wall time。
2. 定量预测：在固定保留评估文本上测 Loss/PPL；不同 tokenizer 的参考模型不能直接按 token PPL 排名，考虑同原始文本 BPB。
3. 推理与生成：固定中文/英文等 prompt、上下文与采样策略，比较 greedy 和固定 seed 采样下的续写质量，保存原始输出。Base Model 不直接按 Chat 模型标准评价。
4. 参考模型：锁定 MiniMind2 104M Base 的真实权重、版本及评估协议，必要时核实训练量和数据许可；相同任务、公平的评分与输出限制。
5. 系统效率：实际 tokens、tokens/s、显存、运行时间、费用、硬件/精度/训练配方一起报告。不同硬件、语料和架构的差距不做单因素因果结论。
6. 实验总结：保留证据与失败案例，用户确认 EXP001 后，独立执行 EXP002，随后 EXP003。三组全部完成后，基于综合质量、效率、资源和目标决定后续 SFT 基础模型。

## 11. 启动时项目状态与下一步（历史快照）

| 环节 | EXP001 | EXP002 | EXP003 |
|---|---|---|---|
| 模型结构配置 | 完成 | 完成 | 完成 |
| Tokenizer 与 Dataset | PASS | PASS | PASS |
| 333项独立归档备份 | PASS | PASS | PASS |
| GPU 专项验收 | PASS | 待执行 | 待执行 |
| 正式运行配置冻结 | 完成 | 待执行 | 待执行 |
| 正式授权 | PASS | 待执行 | 待执行 |
| B08 正式预训练 | 已启动，最后已知 RUNNING | 待执行 | 待执行 |
| 训练产物独立保存 | 待执行 | 待执行 | 待执行 |
| B09 质量与参考对照 | 待执行 | 待执行 | 待执行 |

当前优先事项：完成 EXP001 训练 → 收集和独立保存产物 → B09 → 更新实验笔记 → 下一组单独验收。只要数据和 tokenizer 保持冻结，后两组无需重复正式数据准备，但必须核实实际目标环境的资源、精度、吞吐、严格续训及正式授权。没有必要此时重写核心训练模块或反复调整运行配置。

## 附录 A：关键源码与证据索引

以下为已提供笔记/日志所记录的身份和位置；不是本次重新连接服务器核验的文件。

- 正式源码发布：`LLM_From_Scratch_to_Chat_EXP001_B0614_20261127T051504Z_78273.zip` 及同名 `.release.json`。
- 云端源码：`/root/rivermind-data/source_releases/B0614_e79e352a247664b6/LLM_From_Scratch_to_Chat`。
- GPU 技术报告：`/root/rivermind-data/readiness/exp001_b0614_20261127T051822Z_78711/EXP001/readiness_report.json`。
- 正式候选 SHA256：`dfd9545bf5f6e39f0418c49d1d9edbf64924f1ffbf70ad50070c510a84204710`。
- 数据根：`/root/rivermind-data/llm_experiments`；冻结 inventory SHA256：`0f741fe7ecf9a836a27b2d6498f92a784f326efdfe605962ce9ac7b26d069129`。
- 夸克目标：`/QuarkBackup/LLM_From_Scratch_to_Chat/formal_v002_backup_openlist`。
- 备份凭证：`/root/rivermind-data/independent_backup_staging/quark_openlist_v002/quark_archive_backup_receipt.json`。
- B08 工具：`/root/rivermind-data/B08_EXP001.py`；准备/授权/训练日志位于 `b08_exp001/`；运行 ID `EXP001_B0614_formal_001`。
- MacBook 已覆盖七份 Development Notes，Git status 显示6修改+1未跟踪 B08 文档；尚未收到实际 commit 成功输出。文档变更不重新发布正在训练的源码。

## 附录 B：原始笔记阅读索引

位于 `Development_Notes/Phase_B_Base_Model_Scaling/`：

| 本文 | 项目原笔记 |
|---|---|
| B00 | `B00_overview.md` |
| B01 | `B01_model_capability_target.md` |
| B02 | `B02_hardware_compute_budget.md` |
| B03 | `B03_corpus_selection.md` |
| B04 | `B04_tokenizer_design.md` |
| B05 | `B05_model_scaling.md` |
| B06 | `B06_training_configuration.md` 及 `B06_Training_System/` 内 B06.1、2、3、3.1、3.2、4、10、11、12、13、14 子笔记 |
| B07 | `B07_local_pilot_and_cloud_readiness.md`（最终数据统计与最新备份/授权记录） |
| B08 | `B08_formal_pretraining.md`（冻结配置、实际启动和监控） |
| 全局状态 | `Development_Notes/Development_Log.md`、`Project_Roadmap.md`、`Pending_Verification.md` |

**Phase B 的主线：** 设定可评价目标 → 确定模型与训练预算 → 固定数据及 tokenizer → 完善多卡与训练工程 → 真实验收、备份和授权 → 正式训练 → 证据化评价 → 下一组实验。到目前为止，基础设施和三组原材料准备完毕，第一组正式实验已启动；最终模型质量和 Phase B 完成结论仍待实际实验支持。

## 2026-11-27 — EXP001 正式预训练与 B09 自动化评价完成（最新状态）

证据：`Verification_Evidence/B09_EXP001_Final_Evaluation/run_20261127T134303279236Z.tar`（2,703,360 bytes，SHA256 `2a56222371e8d3cc1418e179b719b1329ed633752073ffa172ada577026438b7`，归档内部21个清单文件逐项哈希通过）；云端终端提供 B08 status/collect 与 B09 远端读回 PASS。已核验本地归档，不代表重新连接服务器或独立恢复远程文件。

| 指标 | 实测值 |
|---|---:|
| 参数数 | 104,030,976 |
| 正式步数 / Token | 10,705 / 701,562,880 |
| 最终 Train Loss / Grad Norm | 2.236272812 / 0.876834154 |
| 最终 Val Loss / PPL | 2.321104975 / 10.186924384 |
| 复算 Val Loss / PPL | 2.321105342 / 10.186928124 |
| 日志窗口聚合吞吐 | 151481.35 tokens/s |
| session_train_s / session_wall_s | 4631.334 / 4683.708 s |
| 峰值 allocated / reserved（allocator） | 6.195 / 6.582 GiB |

训练时间约77.19分钟，session wall 约78.06分钟；按用户报告4元/h估算 session wall 费用约5.20元，不是实际云账单，不包含备份、环境准备、B09 等租用时间。22次固定验证子集 Loss 连续下降；1072条 train 事件，末步为最佳已记录 Val。不能由此推定无过拟合或完整语料评估均通过。

### B09 的预测能力与跨词表比较

| 指标 | MyModel | MiniMind2 Base |
|---|---:|---:|
| 参数数 | 104,030,976 | 104,030,976 |
| Delimiter-free Common-text BPB | 0.823391593 | 0.836429926 |
| Bytes/token | 4.618274893 | 3.630435336 |
| 本地12题诊断 | 4/12 (33.33%) | 1/12 (8.33%) |

共同文本上 MyModel BPB 低约1.56%，bytes/token 高约27.21%。仅限本次转换后共同子集；参考模型训练暴露量、历史词表关联和污染状况未知，不能宣称严格同预算复现或整体能力领先。12题为训练后自拟诊断，不是标准 Benchmark，也不以此作 SFT 门槛。

Native validation 用50×16个样本、BF16 autocast；随机初始化对照 Loss 8.911587，PPL 7417.426537；KV Cache greedy smoke PASS。BPB 按共同 UTF-8 字节加权，不能平均不同文档的 BPB。原文3523篇全部含 `<|im_end|>`，V3 先审计后修订协议，转换后3480篇、3,854,052 bytes，排除43篇超长文档。详见新增 B09 笔记。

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
