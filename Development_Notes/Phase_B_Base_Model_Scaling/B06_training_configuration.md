# B06 — Distributed Training Architecture & Configuration

> **2026-11-30 Stage04 候选设计更新：** 现行维护路径改为 DDP Only，移除 DeviceMesh 与三维并行规划。旧拓扑字段仅保留在历史配置/Checkpoint 兼容协议，TP/PP/FSDP/ZeRO 不可执行。验证入口改为 `python -m Workflows.Phase_B_Base_Model_Scaling.workflow00_verify_ddp_runtime --device cpu`（多进程使用 torchrun）。引入共享 BaseTrainer，保留 Pretraining/SFT 独立 train_step。以下历史设计与验收结论不覆盖、不重跑；新候选仍待 MacBook/GPU 验收。


> 更新：2026-11-26。源码基准：`LLM_From_Scratch_to_Chat_20261126_113445.zip` / 入库包 `LLM_From_Scratch_to_Chat_20261126_132413.zip`；结构整理 Commit：`8f66e38`；B06.10–B07-A 合并入库 Commit：`ba1c0d8`。三组正式模型：EXP001 104M、EXP002 185M、EXP003 经典 d20 561M；d32 取消。本次正式确定四卡 Native DDP + BF16 AMP + FP32 主权重 + Muon + AdamW 主线，B06.5–B06.9 暂缓，保留原编号及扩展基础。保留 FP32 对照，不引入 FP16/FP8 或自研通信算法。

## 1. 本轮已交付边界

B06.1–B06.3 已交付 `ParallelConfig`、DeviceMesh Runtime、DP-aware `InfiniteCyclicBatchSampler`、Config Loader、Mesh/DDP 验证 Workflow 与 Native DDP + FP32 短时训练。仅支持 TP=PP=1；B06.4 已接入 DDP 保存和恢复，正式 GPU 验收仍待云端完成；不得启动正式长程预训练。本轮接入 BF16 AMP 及独立性能开关，更新候选 YAML；依赖文件不变。

## 2. 正式开发顺序

| 阶段 | 内容 | 状态 / 验收范围 |
|---|---|---|
| B06.1 | 并行拓扑、DeviceMesh | 已实现，保留 |
| B06.2 | DP-aware 数据采样 | 已接入 DDP 训练入口 |
| B06.3 | PyTorch Native DDP + FP32、no_sync、各 Rank loss | 已接入，历史 CPU 双进程验证通过 |
| B06.3.1–3.2 | BF16 AMP、Attention 性能开关 | 已接入，CUDA/Flash 验收待完成 |
| B06.4 | Distributed Checkpoint & Strict Resume | 已实现；真实 GPU 验收待完成 |
| B06.5 | PyTorch FSDP2、DCP | 暂缓，非前置条件 |
| B06.6 | ZeRO-1 / DeepSpeed ZeRO-2/3 | 暂缓，非前置条件 |
| B06.7 | Tensor Parallelism | 暂缓，非前置条件 |
| B06.8 | Pipeline Parallelism | 暂缓，非前置条件 |
| B06.9 | 3D DP×PP×TP 集成 | 暂缓，非前置条件 |
| B06.10 | Distributed Optimizer Semantics | 用户 Windows 177 passed、1 deselected；本地通过，云端验收待完成 |
| B06.10.1–10.2 | 算子融合、通信与数据优化 | 已接入可选开关，真实 GPU 测试待完成 |
| B06.11 | Training Monitoring & Distributed Verification | 方案 C 已交付，用户本地复验及云端性能待完成 |
| B06.12 | Training Configuration & Workflow | 已交付；本地复验、B07-A 和 B07-B 待执行，B07-B 后冻结正式值 |

剩余开发主线：B06.11 / B06.12 本地复验 → B07-A Local Pilot → Cloud Readiness & Git Freeze → 云端数据准备 → B07-B Cloud Pilot → 正式配置冻结 → B08 → B09。B06.11 先完成测试、监控实现及本地验证，真实四卡性能和显存验收在 B07-B 执行，不要求在本地完成 GPU 验收。

### 2.1 剩余必做任务的完成条件

- **B06.4**：Rank 0 原子保存完整原始 GPT 权重和 Muon/AdamW 状态、Global Step、训练/模型配置、数据与 Tokenizer 身份；保存各 Rank RNG 和拓扑，恢复对应 RNG 与全局采样位置（`global_step × accumulation × micro_batch_size × dp_size`）。保持单卡 checkpoint 兼容与 Step05 推理加载；严格续训限定相同拓扑、配置与环境。双进程验证连续训练与中断恢复的样本、LR、参数/优化器状态一致性（合理数值容差）；验证不匹配拓扑拒绝续训。
- **B06.10**：保留现有 Muon + AdamW 参数分组及 Weight Tying；确认两优化器更新覆盖全部且不重复、DDP 同步后裁剪、no_sync 累积和同全局 Batch 单卡对照正确。检查各 Rank 参数与优化器状态一致性。不修改 Muon 内部实现；不验证未采用的分片后端。
- **B06.11**：独立 Eval Batch Size 与固定验证范围、Rank 0 原始 GPT 评估、CSV + 控制台日志、全局 Loss、有效 Tokens/s、Step Time、峰值 allocated/reserved 显存、训练及端到端耗时。计时窗口正确同步 CUDA，以最慢 Rank 和全局有效 Token 计吞吐；显存取各 Rank 最大值。明确日志分段续训与 checkpoint 对应关系。本地覆盖单卡回归与双进程 Gloo；NCCL/真实模型规模由 B07-B 完成。
- **B06.12**：在既有 YAML/Loader 和 Workflow 上提供三组候选配置、启动方式、独立产物目录及实际预算核验；保持模型结构不变。World Size 由启动环境传入，正式参数在 Pilot 后冻结；不可将候选配置称为已验证正式配置。

### 2.2 高级并行的处理原则

保留 DeviceMesh、DP×PP×TP 拓扑及编号式 `pipeline09_parallelism/`；不提前增加空模块、不删除已有拓扑校验、不开放未实现后端。FSDP2、ZeRO、TP、PP、3D 均不作为 B07/B08 前置条件，也不要求 8 卡三维并行实训。若 Pilot 未达标，先分析激活、Logits、计算、数据 IO、DDP 通信等瓶颈并调整 Micro Batch/Accumulation；必要时另行批准高级并行扩展。若未来启用分片，必须独立解决 Muon 完整矩阵语义、全局梯度范数、Loss 归一化、Checkpoint 兼容；PP 需解决首尾 Weight Tying。不得默认切片前后数学等价。

## 3. 四卡拓扑与预算（候选，尚未冻结）

硬件候选：单节点 4 × RTX PRO 6000 Blackwell 96GB 或 4 × H100 80GB。比较实际型号、互联、NCCL、吞吐、峰值显存与整节点租金；不预判哪个一定更快。每卡保存完整模型，四卡显存不合并；EXP003 参数相关基础状态约 6.58 GiB/卡，不等于实际峰值，详见 [B02](B02_hardware_compute_budget.md)。

`world_size = DP × PP × TP`，`global_batch_size = micro_batch_size × accumulation × DP`。当前四卡 DP=4、PP=TP=1。按 DP rank 划分独立样本。以下仅为与现有 Loader 接口匹配的候选配置片段，三份 YAML 已加入候选训练与并行配置：

```yaml
parallelism:
  dp_strategy: ddp
  tp_size: 1
  pp_size: 1
```

`world_size=4` 由 `torchrun --nproc-per-node=4` 及调用入口传入；`dp_size` 是 `ParallelConfig` 的计算属性，不写入 YAML。

| 实验 | 每卡 Micro Batch 候选 | 每 Rank Accumulation | Global Batch | Context | Tokens/step | Token Budget | Max Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| EXP001 | 8 | 4 | 128 | 512 | 65,536 | 待核实 | 待计算 |
| EXP002 | 8 | 8 | 256 | 2048 | 524,288 | 3,711,959,040 目标 | 7,080 |
| EXP003 | 4 | 16 | 256 | 2048 | 524,288 | 11,219,763,200 候选 | 21,400 |

固定长度且目标位置均有效时上述关系成立。EXP001 的有效样本数、Epoch 与预算待云端准备后确认；不将历史总训练量当成 Base 预算。EXP002/003 沿用公开历史更新次数候选。正式训练先从较小 Micro Batch 试跑，保持 Global Batch、Context 与 Token Budget 不变，按可行性调整 Accumulation。预算不整除时需记录向上取整后的实际暴露量，不静默修改目标。

### 3.1 其余训练配置候选

正式候选 BF16 AMP，不使用 GradScaler；默认 FP32 保留为 Phase A 及正确性/性能对照。FP32 主权重、梯度与优化器持久状态保持不变。记录实际 TF32、SDPA 及 Muon 内部算术设置。保留现有 AdamW/Muon 基础 LR 3e-4、betas (0.9, 0.95)、Muon momentum 0.95、weight decay 0.1、grad clip 1.0；Linear Warmup + Cosine Decay，无状态 Scheduler，min_lr_ratio=0.1。此前讨论的 Warmup 5%、Validation 约每 2%、Checkpoint 约每 10%、每 50 steps 日志、eval_batch_size=2 与 eval_batches=128 均为候选，不是已冻结值。正式运行须验证评估频率、实际保存/恢复时间与磁盘预算；终步强制评估及保存，保存点须有对应 Validation Loss。最终配置在 B07-B 验收后冻结，严格续训不得随意修改。

## 4. B06 / B07 验收与正式训练门槛

- B06 代码完成条件：剩余四个必做阶段交付，原有单卡接口与相关回归通过，CPU 双进程 DDP 训练/恢复验证通过，候选 YAML/Workflow 可执行，真实 GPU 测试入口已准备。锁定环境中的全量测试仍须实际执行。
- B07-A 本地小规模验证：功能、采样、两优化器、保存/恢复、日志和推理加载；记录环境，完成 Cloud Readiness 与 Git Freeze，不在本地承诺正式大模型长训。
- B07-B 云端：准备正式数据与独立 Tokenizer 后核对模型配置、实际有效 Token 预算；使用候选四卡节点、完整候选 Context 和代表性数据，先分配优化器状态再预热及计时，实测 NCCL、梯度/参数一致性、真实规模 checkpoint 恢复、显存、吞吐、稳定性与成本；无 OOM/NaN/Inf，具备合理显存余量，工期和费用经用户确认；按 B01 校准并冻结质量门槛。不要求高级并行验收。
- 只有 B07-B 通过、配置和预算冻结后才启动 B08。参考 Base 权重未锁定时按 B01 记录对照限制。不将 CPU 短测或理论显存估算视为 GPU 验收。

官方参考入口：[DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)。以下保留为未来扩展参考而非本期验收要求：[FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) · [TP](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html) · [PP](https://docs.pytorch.org/docs/stable/distributed.pipelining.html) · [DCP](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) · [ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)。

## 5. B06.3 实现与验证

并行模块统一位于 `Step04_training_pipeline/pipeline09_parallelism/`，按职责编号组织：

- `parallel01_configure.py`：定义 DP / PP / TP 拓扑。
- `parallel02_runtime.py`：统一设备选择、Process Group 与 DeviceMesh。
- `parallel03_data_parallel.py`：原生 DDP 包装。

本次目录重构不改变训练算法；B06.4 已解除 DDP 保存/恢复限制。

- `pipeline09_parallelism/parallel03_data_parallel.py`：仅使用原生 DDP，绑定 DP 通信组；单设备直接返回 GPT。未实现的 FSDP、ZeRO、TP、PP 显式拒绝。
- `pipeline08_pretrain.py`：从 torchrun 读取 World Size，初始化和清理 Runtime；按 DP Rank 划分 Cyclic Sampler；原始 GPT 构建 Muon + AdamW，DDP Wrapper 用于训练。
- `pipeline07_trainer.py`：前 A-1 个 Micro Batch 使用 `no_sync()`（覆盖 Forward 和 Backward），最后一次正常同步。同步后裁剪梯度并执行原有 Optimizer/Scheduler。各 Rank loss 等权平均（固定长度、无 padding）；Rank 0 用原始 GPT 评估，其他 Rank 在评估点同步。单卡保存/恢复不变。
- 支持 BF16 Autocast，保留 FP32 默认路径，不修改模型参数结构、Muon 内部算术实现和数据存储格式。
- 多卡支持保存或恢复 Checkpoint；不需要持久化的短测仍可传入 `save_checkpoints=False`。正式全局 Batch 和 LR 等超参数仍待冻结；`TrainingConfig.gradient_accumulation_steps` 当前为每个 DP Rank 的累积次数。

Linux CPU/Gloo 验证命令（不需要语料）：

```bash
uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=2 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cpu
```

云端四卡 GPU 短测（仍未执行；不是正式预训练）：

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda
```

回归测试：

```bash
uv run --no-sync python -m pytest Test/test_phase_B/ Test/test_phase_A/test_step04_training.py -v
```

历史 B06.3 实测 PyTorch 2.10.0 CPU，52 项通过；含真实 torchrun 双进程微型 GPT 参数/梯度/Weight Tying/no_sync 对照、真实 Memmap 预训练入口与 Rank 0 评估、原有单设备训练和 checkpoint 回归。单设备与 DDP 的浮点归约顺序可能不同，采用数值容差；本次 CPU 测试中各 DDP Rank 更新后参数逐位一致。历史记录：未执行 CUDA/NCCL、4/8 GPU、正式 104M/185M/561M 训练及分布式断点恢复，不据此宣称 GPU 验收完成。


## 6. 方案 C：BF16 AMP 与独立性能开关（2026-11-26）

标准 AMP：Forward 与 Cross-Entropy 在 `torch.autocast` 内，Backward 在其外且仍位于 DDP `no_sync()` 内；主参数、累积梯度及 Muon/AdamW 持久状态为 FP32，无 GradScaler。RMSNorm/RoPE 内部 FP32，矩阵乘法由 AMP 决定；默认 FP32 Residual Stream。评估由 Trainer 传入相同 amp_dtype。单设备 checkpoint 检查 precision 和各性能开关，旧缺失的性能开关视为默认。B06.4 已接入 DDP checkpoint，真实 GPU 验收待完成。

| TrainingConfig 字段 | 默认 | 作用 |
|---|---|---|
| precision | fp32（实验 YAML 为 bf16） | 标准 AMP |
| flash_attention | false | CUDA BF16 强制 Flash SDPA；不支持时报错，默认自动选择 |
| native_gqa | false | 无 KV Cache 时调用 SDPA enable_gqa；Cache 路径仍使用原 KV 扩展 |
| bf16_residual | false | Autocast 下显式降低 Embedding/Residual dtype，保留 FP32 主权重 |
| compile_model | false | 原地 Module.compile，DDP 前编译；保持原始 state_dict |
| fused_adamw | false | 原生 fused AdamW，Muon 不变 |
| gradient_as_bucket_view | false | DDP Bucket View |
| gradient_communication | fp32 | bf16 可选，仅多 GPU NCCL，须独立检验数值 |
| pin_memory | false | CUDA 数据加载固定页内存 |
| persistent_workers | false | num_workers>0 时才启用 |

正式 YAML 只默认启用 BF16 AMP，其他性能开关按 Pilot 逐个验证，再启用最快的稳定组合。EXP001 的 max_steps/warmup_steps 仍为空，必须由真实数据计算并显式提供；不允许用默认步数冒充正式预算。EXP002/003 的候选步数与四卡全局 Batch 保持原值。不得将四卡配置直接用于单卡而仍宣称全局 Token 预算一致。

CPU 双进程 BF16 功能验证（非 GPU 性能验收）：

```bash
uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=2 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cpu --precision bf16 --bucket-view
```

四卡合成数据 Benchmark（先小 Micro Batch，验证显存余量）：

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow02_benchmark_precision --experiment Experiment_Settings/pretraining_configures/exp003_nanochat_d20_561m.yaml --precision bf16 --micro-batch-size 1 --accumulation-steps 64 --warmup 5 --steps 10 --profile
```

同样配置用 `--precision fp32` 得到 FP32 对照；再分别增加 `--optimize flash_attention`、`--optimize native_gqa`、`--optimize compile_model`、`--optimize fused_adamw`、`--optimize gradient_as_bucket_view`、`--optimize bf16_residual`、`--optimize pin_memory`（可与 `--num-workers 2 --optimize persistent_workers` 配合）。NCCL 下单独试 `--gradient-communication bf16`。`--optimize` 可以重复，组合后必须复测；编译/预热不计入计时，仍应检查是否有重新编译。比较保持 Global Batch 和 Context 不变，按硬件分别记录全局 Tokens/s、最慢 Rank 时间、峰值 allocated/reserved、Loss 和实际 SDPA kernel。Profile 的额外一步不计入吞吐；合成数据无法验收真实 IO、收敛、实际长程成本或断点恢复。

参考：[AMP](https://docs.pytorch.org/docs/stable/amp.html)、[SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)、[DDP comm hooks](https://docs.pytorch.org/docs/stable/ddp_comm_hooks.html)。不需要新增依赖或自研 CUDA/Triton kernel。Fused Linear Cross-Entropy 与 Activation Checkpointing 按真实瓶颈另行设计，尚未接入；CSV、独立验证 Batch 仍按 B06.11 实施。B06.5–B06.9 继续暂缓。

## 7. B06.4 — Distributed Checkpoint & Strict Resume

- 所有 Rank 进入保存函数，汇集各自的 Python/NumPy/Torch CPU 及本地 CUDA RNG；仅 Rank 0 原子保存原始 GPT 权重、完整优化器、训练步数、配置、数据身份与并行拓扑，并广播保存结果。
- 单节点共享文件系统：各 Rank 加载同一文件，恢复本 Rank RNG 和全局采样位置。严格续训不允许改变 DP 数或设备类型。保持原单卡格式和推理所需字段；不支持随机数据增强或分片训练。
- Dataset 指纹由 Rank 0 计算并广播，假设各 Rank 使用同一共享不可变 Dataset。
- 本地没有多 GPU，CUDA/NCCL、实际模型规模及性能验收统一在 B07-B 云端完成；此阶段不启动正式训练。

本地 CPU 验证（可选双进程，无 GPU 要求）：

```bash
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb05_distributed_checkpoint.py -v
```

云端四卡验证（暂缓）：

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume --device cuda --precision bf16 --checkpoint outputs/verification/ddp_resume.pt
```


## B06 子阶段学习笔记索引（2026-11-26）

本节为导航，前述 B06 总体设计、候选参数和历史证据保持不变。已实现阶段详述前因后果和代码职责；B06.10 已补齐专项学习笔记，B06.11 已补齐笔记，B06.12 已补齐学习笔记；交付不等于用户锁定环境或云端验收。

- [B06.1 Parallel Runtime](B06_Training_System/B06_01_parallel_runtime.md)
- [B06.2 Distributed Sampling](B06_Training_System/B06_02_distributed_sampling.md)
- [B06.3 Native DDP](B06_Training_System/B06_03_native_ddp.md)
- [B06.3.1 Mixed Precision](B06_Training_System/B06_03_01_mixed_precision.md)
- [B06.3.2 Performance Optimization](B06_Training_System/B06_03_02_performance_optimization.md)
- [B06.4 Distributed Checkpoint](B06_Training_System/B06_04_distributed_checkpoint.md)
- [B06.10 Optimizer（已交付，CPU 专项通过）](B06_Training_System/B06_10_distributed_optimizer.md)
- [B06.11 Monitoring（已交付，待本地复验）](B06_Training_System/B06_11_training_monitoring.md)
- [B06.12 Workflow（已交付，待本地复验）](B06_Training_System/B06_12_training_workflow.md)

横向记录：[开发日志](../Development_Log.md) · [待验收清单](../Pending_Verification.md)。


## B06 Final Hardening（当前交付）

正式候选默认 `keep_last_n_checkpoints: 3`，底层默认 None；只清理标准步数命名的 checkpoint。关键 Rank 0 边界广播错误，CSV/WandB 独立配置。Manifest 新增词表快照、实际数据统计及 session 状态，Pilot 可以在计划总步数之前保存并暂停，不改变 LR 计划。详见 [收尾笔记](B06_Training_System/B06_13_final_hardening.md) 和 [B07 实施手册](B07_local_pilot_and_cloud_readiness.md)。历史证据保留；新实现仍需本地和云端验收。


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

新增 [B06.14 Training Reproducibility](B06_Training_System/B06_14_training_reproducibility.md)。`training.deterministic` 默认 False；Workflow11 验收选项 `deterministic: true` 在新候选配置中生效，不改数据准备冻结 YAML。
