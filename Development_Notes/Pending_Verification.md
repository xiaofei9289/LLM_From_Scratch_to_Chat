# Pending Verification — 本地与云端验收清单

> 当前基准：`LLM_From_Scratch_to_Chat_20261126_162254.zip`；历史合并 Commit `ba1c0d8` 保留为历史记录，最新 Git commit 未确认。
> B07-A.1 已在 Linux 双卡 FP32 环境通过；证据见 [cloud_full_verification.txt](../cloud_full_verification.txt) 与 [Development Log](Development_Log.md)。B07-A.2 真实语料 CPU/单卡 FP32 已通过；当前任务 B07-A.3.1 Corpus Selection，正式四卡 BF16 及实际规模验收仍待执行。

## 1. 验收原则

L1 代码实现；L2 本地功能验证；L3 真实 GPU 分布式正确性；L4 性能/容量/成本。L2 不自动等同 L3/L4。Windows CPU Gloo launcher 仍存在兼容性问题；Linux 双卡 FP32 已提供替代验收。正式四卡实际验收仍是 B08 的硬门槛。历史结果仅作参考，不预先勾选未获得当前证据的项目。

## 2. B06 / B07-A 功能验收与待办

| ID | 验收任务 | 当前状态 / 完成证据 |
|---|---|---|
| L01 | 结构补丁、旧路径清理、Git diff | 源码合并与旧路径清理已确认；最新 Git commit/diff 待用户确认 |
| L02 | uv lock / sync / pip check | Linux 通过：64 locked、62 installed checked；pytest 9.2.0、HF 1.16.1 已同步至 162254；Windows 新锁文件复验未提供 |
| L03 | 环境 Workflow 与全量 pytest | Linux 62/62；GPU 可见全量 212 passed / 2 skipped / 2 warnings；独立 collect-only 未提供，实际全量运行共 214 项 |
| L04 | topology 拒绝不匹配、checkpoint / resume | Linux 全量回归及双卡 FP32 resume 专项通过；正式四卡与跨 torchrun 重启待验 |
| L05 | CPU Gloo DDP、FP32/BF16 resume | Linux 全量回归通过（仅两项 native CUDA BF16 skip）；Windows 最新 launcher 问题未解决，GPU BF16 不在本次范围 |
| L06 | Distributed Optimizer | Linux 双卡 FP32 专项及 bucket view 对照通过 |
| L07 | Training Monitoring | Linux 全量回归通过；正式规模监控与真实 WandB 待验 |
| L08 | Experiment Runner | Linux 全量回归及 Local Pilot 16/16 通过 |
| L09 | B07-A.2 真实小语料单设备 Pilot | **通过**；真实 WikiText-2、CPU/单卡 FP32、Step 2 暂停/Step 4 恢复完成、推理、指纹及离线复用通过 |
| L11 | B07-A.3.1 正式 Corpus Selection | **当前任务**；核对三组候选 revision、文件列表、许可、历史参考映射及容量；正式下载/编码未执行 |
| L10 | Cloud Readiness / Git Freeze | 待正式数据、预算、评估协议及 commit 确认 |

可选复验命令（Windows 或后续源码变更后使用；不要求重复已通过的 Linux 验收）：

```powershell
uv lock --check
uv sync --locked --inexact --extra hf --group dev
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb06_distributed_optimizer.py -v
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k native_ddp -v
uv run --no-sync python -m pytest Test --collect-only -q
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb07_training_monitor.py -v
uv run --no-sync python -m pytest Test -q -k "not test_cuda_compile_preserves_parameter_identity"
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb05_distributed_checkpoint.py -k topology -v
```

全量 pytest 包含 CPU 多进程测试。Windows 如需复验先设置 `PYTHONUTF8=1`；若 launcher 仍失败，记录失败并使用 Linux 证据，不称 Windows 全量通过。独立 CPU-only 全量回归未执行；本次全量为 GPU 可见环境。不要把缺依赖、失败或 deselect 算成通过。

## 3. B07-B 正式四卡云端验收清单（仍待执行）

当前双卡只提供预验证证据，不勾销正式四卡门槛。

| ID | 项目 | 通过条件 / 证据 |
|---|---|---|
| C01 | 环境、驱动、GPU、互联 | 正式四卡待验；双卡 Linux 环境、NCCL/DeviceMesh 已通过。记录正式型号、拓扑、依赖版本和节点成本 |
| C02 | 完整语料、Train/Val、Tokenizer、Dataset | 可追溯版本/指纹、统计有效 tokens、词表和三组模型一致 |
| C03 | 四卡原生 DDP FP32 | 双卡 FP32 已通过；四卡同 global batch 对照、各 Rank 参数/梯度/完整 optimizer state、裁剪、LR、step 次数仍需验收 |
| C04 | 四卡 BF16 AMP | 数值对照、dtype、optimizer state 一致、无 NaN/Inf，记录 TF32；容差事先确定 |
| C05 | 四卡 Strict Resume | 双卡同一任务内 resume 专项通过；四卡独立 torchrun 重启、样本/RNG/LR/模型/optimizer 一致仍待验 |
| C06 | DDP checkpoint 推理 | Step05 实际加载正确 checkpoint 与 tokenizer 并生成 |
| C07 | FlashAttention / Native GQA | 确认实际 kernel、前后数值误差、速度及显存 |
| C08 | torch.compile | Windows 历史 TritonMissing/deselected；当前双卡因 native CUDA BF16 required 跳过。正式硬件实际通过、预热后计时、参数身份与 checkpoint 兼容、记录重编译 |
| C09 | Fused AdamW / BF16 residual / bucket view | 双卡 FP32 bucket view 数值检查通过；正式硬件逐项验证数值、速度、显存，不默认加速 |
| C10 | BF16 gradient communication | NCCL 独立对照；通信收益和误差；组合后复验 |
| C11 | Pinned Memory / Workers / 真实 IO | 吞吐、稳定性、真实数据读取；不是合成数据估算 |
| C12 | 实际模型规模 Pilot | 三组候选 context、优化器状态分配后显存、稳定性、吞吐与耗时 |
| C13 | 预算、配置与质量门槛冻结 | 实际 tokens/step、max_steps、LR、checkpoint/评估频率、GPU 选择、费用和质量目标获确认 |

云端示例命令（只在实际四卡节点执行，不是正式预训练）：

```bash
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda --precision bf16
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow03_verify_distributed_resume --device cuda --precision bf16 --checkpoint outputs/verification/ddp_resume.pt
```

注意微型 resume Workflow 不是实际 561M 规模验证。Benchmark 入口与候选参数见 [B06.3.2](Phase_B_Base_Model_Scaling/B06_Training_System/B06_03_02_performance_optimization.md)。实际长程规模的 checkpoint 验证须单独设计并运行。若选用 FP32 对照的严格 resume，使用独立 checkpoint 路径。

## 4. 统一实测记录模板

| 字段 | 实际值（执行后填写） |
|---|---|
| 验收 ID / 日期 / commit / 配置指纹 | 待填 |
| 设备 / 软件版本 / world size / backend | 待填 |
| 数据版本 / context / micro batch / accumulation / global batch | 待填 |
| 精度 / TF32 / 优化开关 / 实际 SDPA kernel | 待填 |
| 命令 / 日志与产物路径 | 待填 |
| Loss / 梯度范数 / 数值容差 / 误差 | 待填 |
| warmup / timed steps / 最慢 Rank step time / tokens/s | 待填 |
| 最大 allocated / reserved / 显存余量 | 待填 |
| 训练耗时 / 节点价格 / 预算 | 待填 |
| 结果（通过/失败/跳过/未运行）及问题 | 待填 |

## 5. 正式训练 Go / No-Go

- [x] B06 必要代码完成，Linux 锁定环境双卡 FP32 回归通过；Windows launcher 兼容性保留，GPU BF16 跳过项纳入 B07-B。
- [ ] B07-A 与 Cloud Readiness 完成，代码基准可追溯。
- [ ] B07-B C01–C06、C12–C13 通过；计划启用的可选优化通过 C07–C11 对应检查，未启用项明确记录为不适用。
- [ ] 三组实验正式配置、Token 预算、成本与质量目标已冻结并获确认。

若出现 OOM、NaN/Inf、恢复不一致或成本超预算，先定位并调整候选配置，再复验；不直接开启未实现的 FSDP/ZeRO/TP/PP。全部必要项满足后才启动 B08。

B06.11 新监控：C12 补充 CSV 全局 Token/最慢 Rank 窗口吞吐/峰值显存核对；如启用 WandB，另验真实 SDK/认证或 offline、恢复分 session、CSV 作为原始记录。


B06.12 补充：执行 `uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb01_model_configs.py Test/test_phase_B/test_phaseb08_experiment_runner.py -v`，再执行 `uv run --no-sync python -m pytest Test -q -rs`。Triton 不可用时 CUDA compile 测试会 skip；C08 云端必须真实运行 `uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb04_mixed_precision.py -k test_cuda_compile_preserves_parameter_identity -v -rs` 并得到 `1 passed`。B07-A.2 已验证真实小语料和真实 Tokenizer 推理；B07-B 后冻结正式候选（EXP001 预算、其余候选预算、数据路径及特殊 Token 协议）。


## B06 收尾 / B07-A 附加验收（2026-11-26，当前状态）

| ID | 验收项 | 状态/条件 |
|---|---|---|
| H01 | 整数配置和日志开关 | Linux Local Pilot 及全量回归通过 |
| H02 | Retention / Tokenizer 快照 / Manifest / 主动暂停 | Linux 专项与真实 Pilot 脚本产物断言均通过；独立归档及直接二进制复核未执行 |
| H03 | Rank 0 异常传播 | Linux CPU Gloo 故障注入通过（16/16 专项）；NCCL 故障传播仍待验证 |
| H04 | 真实小语料 BPE → Dataset → 暂停 → 独立进程恢复 → 推理 | 真实外部 WikiText-2 独立 CPU 与单卡 GPU 实验通过，非仅 fixture |
| H05 | 审计、原始文件 SHA、独立评估集、训练有效数据量 | WikiText-2 源 SHA 与 Train/Val 精确重合检查通过；正式语料、独立评估集与污染审计待执行 |
| H06 | Cloud Readiness | `workflow07` 预算/磁盘/环境预检；不得替代真实 Pilot |
| H07 | 锁定环境全量 pytest | Linux GPU 可见全量 212 passed / 2 skipped / 2 warnings；正式 BF16/compile 待补验 |

[完整执行步骤与 Go/No-Go](Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。不要求本地执行真实多 GPU 测试。

历史合并补丁交付证据（不是当前验收结论）：较广 CPU 回归 135 passed / 3 skipped / 3 errors（旧数据 fixture 缺 tiktoken）；最终受影响模块复测 59 passed / 1 skipped（真实 tokenizer Pilot 缺 tiktoken）。详见 Development_Log；不是两个不重叠的测试集合，也不是锁定环境全量通过。

## B07 下载与数据向量化附加验收（历史 133612；当前 162254）

| ID | 验收项 | 状态 |
|---|---|---|
| H08 | HF 固定 revision、HTTP/local 兼容、实际文件 SHA | 模拟分流/Reader 通过；HF SDK 1.16.1 声明、安装、锁定通过；真实 WikiText-2 下载及 `HF_HUB_OFFLINE=1` 复用通过；正式语料规模待验证 |
| H09 | 向量化 Sample Index 和 X/Y 与旧实现一致 | CPU 合成数据等价通过，Linux 锁定环境全量回归通过 |
| H10 | 真实数据索引构建、读取速度和 GPU 训练吞吐 | 合成 CPU 微基准已记录，云端 C11 实测待执行 |

`uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb10_data_performance.py -v -rs`；可在修改后复验；当前 Windows 专项 10/10，Linux 全量已通过。HF 依赖同步见 B07 手册。

## B07-A.1 / B07-A.2 验收证据与当前清单

- 环境脚本：24 PASS / 0 FAIL / 3 SKIP；完整脚本：29 PASS / 0 FAIL / 2 SKIP。两次脚本统计不与 pytest 用例数相加。
- Full pytest：212 passed / 2 skipped / 2 warnings；Local Pilot 16/16 包含在回归覆盖中。
- GPU FP32 DDP、bucket view、distributed optimizer、resume 已通过；原生 BF16 硬件不支持。两类警告（fork、broadcast_buffers）记录为非阻塞，后续实测稳定性和接口语义。

- [x] 环境、依赖、核心模块导入、Linux 全量回归与双卡 FP32 专项。
- [x] 固定真实小语料来源及 SHA/revision；实际 HF 下载、离线复用通过。
- [x] 独立准备目录与 Run ID 的 CPU Pilot 通过；依据脚本断言及运行日志核对产物和指标。
- [x] 单卡 FP32 Pilot 通过；CPU/GPU source、tokenizer、dataset fingerprints 一致。
- [x] 实验结果已写入本批文档。
- [ ] 用户归档脚本、原日志、关键实验产物并确认最新 Git commit。
- [ ] B07-A.3.1：三组正式数据来源/版本/许可/分片及容量决策。
- [ ] 正式下载、四划分/污染审计、BPE/Dataset、Cloud Readiness、四卡验收。

结论：B07-A.1 通过（Linux 双卡 FP32 范围）；B07-A.2 通过（真实小语料 CPU/单卡 FP32 功能范围）；正式训练仍为 No-Go。真实模型规模、四卡 BF16、跨 torchrun 恢复、NCCL 故障传播、WandB、Windows launcher 仍待验。


本轮 B07-A.2 证据：`real_corpus_local_pilot.log` SHA256 `dd42d6f509848bf5fb2442d11fd32f38b83c3fd206639310c606b1549ca9b6b2`，实验 `b07a2_20261126T083337Z_wOshCw`。脚本检查结果通过；尚未直接复查云端 checkpoint 二进制，也未重新执行全量测试。完整指标见 [Development Log](Development_Log.md)。
