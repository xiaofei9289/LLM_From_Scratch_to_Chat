# B02 — Hardware & Compute Budget（硬件与计算预算）

> 日期：2026-11-25  
> 更新：2026-11-26；当前路线基准：`LLM_From_Scratch_to_Chat_20261126_083106.zip`（历史资源估算保留）。  
> 前置：[B00 Overview](B00_overview.md)、[B01 Model Capability Target](B01_model_capability_target.md)  
> 状态：预算方法与候选实施路线已设计；未进行真实规模 GPU 测试，正式预算、批量及设备尚待确认；正式候选 BF16 AMP，保留 FP32 主权重及对照。  
> 范围：仅更新设计文档，不修改核心源码；保留三组模型配置，明确四卡 DDP 主线。

## 1. 目标与前因后果

B00 决定训练什么模型，B01 决定怎样评价模型，B02 决定能否以可接受的资源完成训练。先计算静态下限和训练量，再测量真实吞吐与峰值显存，最后确定资源方案；不能把能加载模型等同于能训练，更不能把能训练一步等同于能完成数十亿 Token 的训练。

```mermaid
flowchart TD
    A[B00/B01: 三组模型与能力目标] --> B[模型参数量、词表、Context、Token 预算]
    B --> C[显存下限与训练 FLOPs]
    C --> D[现有硬件与 FP32 基线]
    D --> E{真实规模训练是否可行?}
    E -->|显存或吞吐受限| F[降低 Micro Batch / 检查实际瓶颈 / 云端四卡 DDP]
    E -->|初步可行| G[B03-B06: 数据与正式配置]
    F --> G
    G --> H[B07: Pilot 实测显存、吞吐、续训]
    H --> I{资源与质量门槛满足?}
    I -->|是| J[B08: 正式训练]
    I -->|否| K[记录瓶颈、明确批准预算或配置修订]
    K --> H
```

## 2. 已确定的模型与待核实预算

| 项目 | EXP001 | EXP002 | EXP003 — Classic d20 |
|---|---:|---:|---:|
| 自研模型 | MyModel-MiniMind | MyModel-Nanochat | MyModel-Nanochat-d20 |
| 参考模型 | MiniMind2 Dense Base 104M | sh-lee/nanochat-d12-base 185.60M | 经典 Nanochat d20 561M |
| 参数量 P | 104,030,976 | 184,830,720 | 560,712,960 |
| vocab_size | 6400 | 65536 | 65536 |
| d_model | 768 | 768 | 1280 |
| n_layers | 16 | 12 | 20 |
| n_heads / n_kv_heads | 8 / 2 | 6 / 3 | 10 / 2 |
| d_ff | 2048 | 4096 | 5184 |
| Context Length | 512（候选） | 2048（候选） | 2048（候选） |
| Corpus | pretrain_hq.jsonl | FineWeb-Edu | FineWeb-Edu（历史分片待核验） |
| Training Tokens | 参考权重实际预算待核实 | 目标 3,711,959,040 | 候选 11,219,763,200 |
| 正式候选计算精度 | BF16 AMP | BF16 AMP | BF16 AMP |

不将 EXP001 的训练预算凭空设为固定 20 Tokens/Parameter。B00 记录的 MiniMind2 约 1.6GB pretrain_hq.jsonl 是原始文件规模，不等同于有效训练 Token 数；系列多阶段约 4B Tokens 也不等同于该 Base Checkpoint 的预训练量。需在 B03/B06 核实数据版本、实际编码及有效预测位置、Epoch 和参考训练配置。EXP002 的目标量来自参考模型 7080 × 524288，不代表必须使用同样的全局 Batch 或更新次数。若目标预算不可行，明确提出修订并记录比较限制，不自动缩减。

现有本地 GPU：RTX 3060 Ti（8GB，Ampere）。Phase A 已验证小模型 CUDA 流程；实际空闲显存、CPU/RAM/SSD、驱动与 NCCL 支持需实机确认。

## 3. 当前源码的资源限制

以下资源限制沿用历史检查并按当前 `083106.zip` 的 DDP 接入状态理解：

| 文件 | 当前实现 | B02 影响 |
|---|---|---|
| `Step04_training_pipeline/pipeline01_configure.py` | 接受 `precision=fp32/bf16`；默认 micro batch 8、累积 4 | 正式规模不能照搬默认配置 |
| `Step04_training_pipeline/pipeline07_trainer.py` | FP32 或 BF16 Autocast forward + FP32 CE；逐 micro batch 反传 | 已支持梯度累积与 DDP no_sync |
| `Step04_training_pipeline/pipeline03_optimizer.py` | Block Linear 权重 Muon，其余 AdamW | 按不同优化器估算状态 |
| `Step03_model/model03_GPT_model/gpt_model.py` | 全量 LM Head 输出 B×T×V | 大词表显存压力 |
| `Step04_training_pipeline/pipeline02_loss.py` | PyTorch F.cross_entropy，全量 logits | Loss、梯度和临时张量须另计 |
| `Step03_model/model01_components/component04_attention.py` | repeat_interleave 扩展 KV heads 后使用 SDPA | GQA 投影节省参数不等于训练 attention workspace 等比例下降 |
| `Step04_training_pipeline/pipeline06_evaluator.py` | 已接受可选 amp_dtype，Trainer 按配置传入 | 训练内验证使用相同 AMP 策略 |
| `Step04_training_pipeline/pipeline05_checkpoint.py` | 保存模型、优化器、配置、RNG，CPU 加载 | 需测量真实规模保存/恢复峰值和磁盘占用 |
| `Step02_data/data06_data_loader.py` | 训练由 `InfiniteCyclicBatchSampler` 按 DP Rank 分配；有限 Validation loader 直接使用 PyTorch DataLoader，不重复实现 DistributedSampler | Native DDP 训练采样由 Cyclic Sampler 承担；本行不代表新增 GPU 验收 |

## 4. 显存预算

总峰值显存包含：参数、梯度、优化器状态、Activations、Logits/Loss、CUDA context、缓存及临时 workspace。下面使用 GiB=2^30 bytes，MB/GB 若使用十进制将另标。

### 4.1 参数相关张量

设 P_M 为 Block Linear 权重（Muon），P_A 为其余参数（AdamW）；P=P_M+P_A。假设 FP32 权重、梯度、Muon 一份动量、AdamW 两份矩：

- 权重 4P bytes；梯度 4P bytes。
- 优化器状态 4P_M+8P_A bytes。
- 三者合计 12P_M+16P_A bytes（估算，不是整次 step 的峰值）。

| 项目 | EXP001 | EXP002 | EXP003 — Classic d20 |
|---|---:|---:|---:|
| P_M | 99,090,432 | 134,479,872 | 476,774,400 |
| P_A | 4,940,544 | 50,350,848 | 83,938,560 |
| 权重 GiB | 0.388 | 0.689 | 2.089 |
| 梯度 GiB | 0.388 | 0.689 | 2.089 |
| 状态 GiB | 0.406 | 0.876 | 2.402 |
| 合计 GiB | 1.181 | 2.253 | 6.579 |
| 单份训练 Checkpoint 张量量级 GiB | 0.793 | 1.565 | 4.490 |

状态数量/精度以安装的 PyTorch 实际 optimizer.state_dict 为准。Muon 正交化、AdamW foreach 等临时内存、序列化元数据及内存碎片未包含；共享 Embedding/LM Head 只计一次。Checkpoint 不含普通梯度，原子保存需预留临时文件空间。

### 4.2 Logits、Loss 和 Activations

Logits 元素数 = B_micro × T × V。FP32 单元素 4 bytes，BF16/FP16 2 bytes。以下使用 B00 各自候选 Context：EXP001 T=512、EXP002/003 T=2048（正式长度在 B06 确认）；EXP003 与 EXP002 的 Logits 形状和该项显存相同。BF16 列是 AMP 下单份低精度 Logits 的候选估计：

| Micro Batch | EXP001 FP32 GiB | EXP001 BF16 logits GiB | EXP002 FP32 GiB | EXP002 BF16 logits GiB |
|---:|---:|---:|---:|---:|
| 1 | 0.012 | 0.006 | 0.500 | 0.250 |
| 2 | 0.024 | 0.012 | 1.000 | 0.500 |
| 4 | 0.049 | 0.024 | 2.000 | 1.000 |
| 8 | 0.098 | 0.049 | 4.000 | 2.000 |

相同 Micro Batch 和 dtype 下，EXP002 的单份 Logits 是 EXP001 的 40.96 倍（2048/512 × 65536/6400）。默认 micro batch=8 时，EXP002 单份 FP32 Logits 已达 4 GiB；与参数相关张量之和约 6.25 GiB，不能将其视作实际峰值。EXP001 的较短 Context 和小词表降低该项开销，但 16 层激活仍须实测。

这只是一份 Logits，实际 Cross-Entropy 可能出现 FP32 转换及额外保存的张量。训练中各层 MLP、RoPE、Norm 和 Attention 还保存反向传播所需数据，随 B_micro、T、L、D、F、dtype、SDPA backend 变化。普通 attention 的显式 score 矩阵随 T² 增长；融合 SDPA 可能避免显式物化，但不能假定当前 CUDA 路径一定启用了 Flash Attention。以 profiler 和 peak allocated/reserved 实测为准。

## 5. Precision 设计

保留 FP32 对照路径，正式候选使用 BF16 AMP（不使用 GradScaler，不引入 FP16 AMP）。主权重、梯度、优化器持久状态仍为 FP32，基础状态预算不因此减半。参考模型的 BF16 记录仅用于历史对照，不直接预测本项目吞吐量。FP32 张量不等于所有底层算子严格 IEEE FP32（TF32 或 Muon 内部计算可能有独立设置）；保留现有行为并记录实际版本与设置。若显存受限，先测 Micro Batch、激活占用与通信开销，优先调整 Batch；只有证实参数状态瓶颈时才考虑分片。

## 6. Batch 与训练步数

固定完整序列、所有目标位置有效时（单卡 DP=1）：

`tokens_per_step = micro_batch_size × context_length × gradient_accumulation_steps × dp_size`

`world_size = dp_size × pp_size × tp_size`。TP/PP 不新增独立样本；按照 DP rank 采样。PP microbatch 数与外层累积的关系在 PP schedule 接入时验证。

实际有 ignore/padding 时以有效标签计数为准；梯度累积每个 micro batch 后立即 backward，减少同时驻留的激活，不减少总计算量。当前 mean loss 的等权累积对等有效 Token 数批次成立；若有效数量不等需独立验证权重口径。

EXP001 T=512（训练总量未知，以下仅演示 Batch 关系）：

| Micro Batch | Accumulation | Tokens/Step | 每 1B Tokens 所需 Steps（向上取整） |
|---:|---:|---:|---:|
| 1 | 16 | 8192 | 122071 |
| 2 | 16 | 16384 | 61036 |
| 4 | 8 | 16384 | 61036 |
| 8 | 4 | 16384 | 61036 |

EXP002 T=2048：

| Micro Batch | Accumulation | Tokens/Step | Steps 达到 3,711,959,040 |
|---:|---:|---:|---:|
| 1 | 16 | 32768 | 113280 |
| 2 | 16 | 65536 | 56640 |
| 4 | 8 | 65536 | 56640 |
| 8 | 8 | 131072 | 28320 |
| 8 | 32 | 524288 | 7080 |

以上只是候选算术关系，不是最终超参数。若训练总量不是 Tokens/Step 的整数倍，向上取整会略超预算；B06 明确最后一步处理与实际 Token 计数。推荐从 Micro Batch=1、Context=2048 的短测开始，逐步增加并测吞吐；EXP001 可从实际 Context 下的 1/2/4 开始。正式全局 Batch 候选在 B06.12 配置，B07-B 根据学习率、更新次数、Muon 开销和吞吐冻结。直接照搬参考 Batch 可能让累积次数过大。严格续训不可随意修改 max_steps、LR schedule 或数据身份；试跑使用独立产物目录，不冒充正式训练前几步。

## 7. FLOPs 与时间预算

粗略估算 dense decoder-only 训练计算量 C≈6×P×N（N 为训练预测 Tokens），不是精确 FLOP 计数。当前 tied embedding 矩阵仍参与 LM Head 运算；公式未显式计算 attention T²、softmax、norm、优化器等开销。

| 实验 | 6P FLOPs/token | 训练 FLOPs |
|---|---:|---:|
| EXP001 | 6.242×10^8 | 每 1B Tokens 约 6.242×10^17（0.624 EFLOP）；实际预算待核实 |
| EXP002 | 1.109×10^9 | 3.712B Tokens 约 4.117×10^18（4.117 EFLOP） |
| EXP003 | 3.364×10^9 | 11.220B Tokens 约 3.775×10^19（37.75 EFLOP） |

可进一步使用矩阵乘法近似：6×(Attention 投影+MLP+LM Head 参数量) + 6×L×T×D（假设因果三角 QK/AV，forward/backward 约三倍 forward）。EXP001 T=512 时约 6.618×10^8 FLOPs/token（每 1B Tokens 约 0.662 EFLOP）；EXP002 T=2048 时约 1.222×10^9 FLOPs/token、约 4.54 EFLOP，总量仍不含其他开销，实际实现可能进行更多运算。不能按总参数一致断言同 FLOPs；参考模型 untying 与 ReLU² 分配不同。

真实训练时间以 B07 实测端到端优化器步吞吐为准：

`训练小时 = N / (有效 tokens_per_second × 3600)`

| 吞吐假设 (tokens/s) | EXP001 每 1B Tokens 小时 | EXP002 小时 | EXP002 天 |
|---:|---:|---:|---:|
| 1000 | 277.78 | 1031.10 | 42.96 |
| 2500 | 111.11 | 412.44 | 17.18 |
| 5000 | 55.56 | 206.22 | 8.59 |
| 10000 | 27.78 | 103.11 | 4.30 |
| 25000 | 11.11 | 41.24 | 1.72 |
| 50000 | 5.56 | 20.62 | 0.86 |
| 100000 | 2.78 | 10.31 | 0.43 |

这些是情景分析，不是特定 GPU 的吞吐预测。参考 sh-lee 报告两张 A100 80GB BF16 约 3.6 小时，即约 286k tokens/s 合计；不同实现、精度、设备、批量和计时口径不能照搬。实际预算另计数据准备、评估、Checkpoint、重启和空闲时间，建议初期增加 20–30% 工期余量（不是已测开销）。

EXP003 额外规划：T=2048、V=65536 时单份 FP32 Logits 为每序列 0.5 GiB；与 EXP002 同口径。候选全局 Batch 256 序列（524,288 Tokens/step），11,219,763,200 Tokens 对应 21,400 steps。四卡 DDP、每卡 Micro Batch=4 时，每 Rank 累积 16 次；不要求 8 卡或三维并行验证。假设端到端 50k tokens/s，纯训练约 62.33 小时；不是实际 GPU 预测。若唯一存储 Token 恰为 11.220B，uint16 约 22.44 GB，另计原文、索引及 checkpoint。分片显存仅按常驻状态估算，不能除以 GPU 数量得到实际峰值。

## 8. 硬件与成本选择

| 设备 | 用途建议 | 限制 |
|---|---|---|
| RTX 3060 Ti 8GB（已有） | 三组小规模功能验证；不作为大模型正式训练承诺 | 可用显存与吞吐未测，不承诺满长度可训练 |
| 4 × RTX PRO 6000 Blackwell 96GB | 云端正式训练候选 A（单节点 DDP） | 确认实际 GPU 版本、PCIe 拓扑与 NCCL 性能 |
| 4 × H100 80GB | 云端正式训练候选 B（单节点 DDP） | 确认 SXM/PCIe 版本、实际互联与 NCCL 性能 |

优先在单节点四卡执行 Native DDP + BF16 AMP Pilot（另测 FP32 对照）（DP=4、PP=TP=1）。DDP 每卡保留完整模型、梯度与优化器状态，不合并四卡显存；EXP003 基础状态约 6.58 GiB/卡，仍需计入 Activation、Logits、DDP Buckets、workspace 等并实测峰值。B06.5–B06.9 暂缓，不是正式训练前置条件。推荐选择满足显存余量和完成期限的最低总成本方案，而非只比较小时单价。

四卡全局 Batch 候选（从 micro batch=1 的短测逐步提高，不保证下表峰值可行）：

| 实验 | 每卡 Micro Batch | 每 Rank Accumulation | Global Batch | Tokens/Step | Max Steps |
|---|---:|---:|---:|---:|---:|
| EXP001 | 8 | 4 | 128 | 65,536 | 待数据核实 |
| EXP002 | 8 | 8 | 256 | 524,288 | 7,080 |
| EXP003 | 4 | 16 | 256 | 524,288 | 21,400 |

比较硬件须保持同一模型、Context、全局 Batch、精度与计时口径；记录 GPU 互联、SDPA/TF32 实际设置、全局有效 Tokens/s 和四卡实例总价。训练成本用全节点小时价计算，不能将单卡价格直接套用。

云端 GPU 成本 = 实际租用小时 × 每小时实例单价 + 存储/流量等费用。示例：若 EXP002 实测 50k tokens/s，则约 20.62 小时纯训练；若假设四卡整节点 $6.00/h，则约 $123.72，另计准备、评估和存储。此价格与吞吐均为示例。Runpod 官方动态价格页：https://www.runpod.io/pricing （动态报价入口，本轮未查询实时价格；实际地区/实例报价需下单时确认）。本地电费 = 平均整机输入功率 kW × 小时 × 电价，非仅 GPU TDP。

## 9. 主存、存储与数据准备

训练 Token 数不等于唯一语料 Token 数（可能重复遍历）。若恰好准备 3.712B 个存储 Token，uint16 二进制约 7.424 GB（6.91 GiB），uint32 约 14.848 GB（13.83 GiB）；实际还要计文档 offsets、索引、原始 Parquet、临时文件和多个 Checkpoint。词表 65536 对应最大 ID 65535 时 uint16 足够，B04 以实际 token id 范围为准。索引中 sample_index int64 双列及 shuffle_index int64 单列在约 1.813M 个样本时共约 43.5 MB，文档索引/offsets 另计。现有构建索引的 Python lengths 列表及 BPE 训练也占用主存，不因 memmap 就自动解决。建议至少检查 32GB RAM 和 100GB 空闲 SSD 作为初始规划，较大语料/多版本产物需扩充（不承诺充足）。B03 按实际文件大小、唯一语料量、Tokenizer 训练样本、索引和备份规划。修正后的 B00 已确认 Step02 使用跨文档逻辑 Token Stream 采样：每篇添加 BOS，短文档不因不足 T+1 而丢弃；每个 split 的可用样本数为 floor((stored_tokens−1)/T)，前后样本可共享一个边界 Token。不同文档之间没有额外 attention 隔离。存储 Token 数、可用预测位置与累计训练暴露量须分别统计。

## 10. B07 Pilot 执行与通过条件

先在本地记录环境：

```powershell
nvidia-smi
uv run --no-sync python -c "import torch; print(torch.__version__); print(torch.cuda.get_device_name()); print(torch.cuda.mem_get_info()); print(torch.cuda.is_bf16_supported())"
```

以上仅采集信息，不启动训练。Pilot 使用真实候选模型配置和有效代表性数据，独立版本目录；先执行一个完整 optimizer step（触发惰性状态分配），再做若干 warmup 和至少约 20–50 个可计时稳定 step，按需要延长。试跑 B_micro=1，然后逐步提高；固定 Context 和有效 tokens/step 进行公平吞吐测试，记录精度与累积。不要为了避免 OOM 静默缩短正式 Context。

- 计时前后 CUDA synchronize，记录实际有效预测 tokens/s、秒/step、峰值 allocated/reserved、驱动可用显存、GPU 型号、dtype、SDPA 后端、CPU RAM 及 IO；至少包括第二步及 optimizer step。
- 检查 loss/grad finite、梯度累积、两优化器、Checkpoint 保存/重新加载、真实规模严格续训、评估和推理，分别测量峰值；预留约 15–20% 运行余量作为建议安全目标，非硬件保证。
- 在云卡正式投入前使用相同配置短测，估算含开销工期与总成本。保存日志、配置和数据/Tokenizer 身份，按 B01 使用独立 Calibration 确定质量门槛，不触碰最终 Test。

通过条件：真实候选长度可运行、无 OOM/NaN/Inf，保存与恢复正常，有可重复的稳定吞吐与峰值显存，预计工期与费用获用户确认；未达到则记录原因，不宣称正式训练可行。

## 11. 当前决策与后续依赖

1. 以最新 B00/B01 为准：EXP001 MiniMind2 路线 104.03M，EXP002 sh-lee 路线 184.83M；新增 EXP003 560.71M，对标经典 d20。
2. 保留 Phase A FP32 实现和冻结 Tag。支持 BF16 AMP，保留 FP32 对照；不采用 FP16 AMP。
3. 本地先验证，三组均不直接启动全量训练；正式训练优先评估上述两种单节点四卡 Native DDP + BF16 AMP 方案；最终以实测和费用选择。
4. EXP001 Token 目标待 B03/B06 核实；EXP002 3.712B 保持目标、EXP003 11.220B 为候选目标，预算不够时明确讨论而非自动修改。
5. B02 预算设计完成，预算未冻结：尚无本地真实规模显存/吞吐、用户最长训练时间及费用上限，也没有实际云实例测量；B03–B06 完善配置，B07 最终验收和确认预算。正式启动 B08 前需要用户确认最长训练时间、费用上限及任何预算修订。

当前下一步 B06.4 — Distributed Checkpoint & Strict Resume；B03/B04 已完成候选设计，实际语料、Tokenizer 与 Dataset 产物仍留到云端准备。

## 参考资源

以下为已有设计文档中的参考入口，本轮未重新外部核验。

- NVIDIA RTX 3060/3060 Ti 规格：https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/
- PyTorch AMP：https://docs.pytorch.org/docs/stable/amp.html
- PyTorch AMP examples：https://docs.pytorch.org/docs/stable/notes/amp_examples.html
- 参考模型训练记录：https://huggingface.co/sh-lee/nanochat-d12-base （历史记录沿用 B00/B01，非本轮独立复评）
- 云端报价入口：https://www.runpod.io/pricing

本文件只进行源码检查、理论估算和预算方法设计；没有执行 GPU 训练、实测 GPU 吞吐、下载权重或变更核心源码。
