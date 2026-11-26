# Pending Verification — 本地与云端验收清单

> 基准：`LLM_From_Scratch_to_Chat_20261126_113445.zip` + B06 Final Hardening / B07-A / Cloud Readiness 合并补丁；本地合并入库 Commit：`ba1c0d8`（打包 `LLM_From_Scratch_to_Chat_20261126_132413.zip`）。B06.11/12 源码已确认合并；用户锁定环境复验尚未提供。
> 历史记录与本次专项实测分开标注；不是锁定环境全量验收。真实多 GPU / NCCL 验收延后至 B07-B。

## 1. 验收原则

L1 代码实现；L2 本地功能验证；L3 真实 GPU 分布式正确性；L4 性能/容量/成本。L2 不自动等同 L3/L4。当前本地无多卡，CPU Gloo 可选（环境支持才运行），不以缺少 GPU 阻塞代码开发。云端实际多卡验收是 B08 正式训练的硬门槛。历史结果仅作参考，不预先勾选未获得当前证据的项目。

## 2. 本地待完成（B06 / B07-A）

| ID | 验收任务 | 当前状态 / 完成证据 |
|---|---|---|
| L01 | 应用结构补丁、删除 3 个旧路径，检查 Git diff | 094344 源码已确认合并、旧路径已清理；Git diff 仍待用户核对 |
| L02 | uv lock --check、uv sync --locked --inexact | 待在用户锁定环境复验 |
| L03 | 新环境 Workflow、pytest collect-only、全量 pytest | B06.10 用户 Windows 实测 177 passed, 1 deselected；B06.11 / B06.12 待本地复验 |
| L04 | B06.4 topology 拒绝不匹配、单设备 checkpoint / resume | B06.10 用户 Windows 回归通过；B06.11 待复验 |
| L05 | CPU Gloo DDP、FP32/BF16 严格 resume | 用户 Windows CPU Gloo 两次专项通过（2 passed 各一次）；B06.10 回归通过 |
| L06 | B06.10 参数覆盖/不重复、同步及裁剪、更新对照 | 用户 Windows 单设备 5 passed，Gloo 2 passed（两次），最终 177 passed, 1 deselected |
| L07 | B06.11 CSV、固定验证范围、计时/续训日志 | 方案 C 已交付；Linux CPU 回归 103 passed、2 skipped（含 Gloo 入口）；用户本地复验待执行 |
| L08 | B06.12 YAML、启动入口、数据预算/产物 | 已交付；Linux CPU 109 passed、2 skipped（含入口专项与双进程 Gloo），用户锁定环境复验待执行 |
| L09 | B07-A 单设备 Pilot（小语料、保存、恢复、推理加载） | 待进行 |
| L10 | Cloud Readiness / Git Freeze | 待确认 commit、依赖、数据及运行手册 |

本地命令（基于结构补丁后的路径）：

```powershell
uv lock --check
uv sync --locked --inexact
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb06_distributed_optimizer.py -v
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k native_ddp -v
uv run --no-sync python -m pytest Test --collect-only -q
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb07_training_monitor.py -v
uv run --no-sync python -m pytest Test -q -k "not test_cuda_compile_preserves_parameter_identity"
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb05_distributed_checkpoint.py -k topology -v
```

全量 pytest 包含 CPU 多进程测试，不要求多 GPU；若 Gloo 在本地不可用，记录具体失败原因并有选择地排除相应测试，不称全量通过。真实多 GPU Workflow 暂不执行。不要把缺依赖造成的收集错误算成跳过。

## 3. B07-B 云端验收清单（全部待执行）

| ID | 项目 | 通过条件 / 证据 |
|---|---|---|
| C01 | 环境、驱动、GPU、互联 | 记录实际型号、拓扑、依赖版本和节点成本；NCCL 可用 |
| C02 | 完整语料、Train/Val、Tokenizer、Dataset | 可追溯版本/指纹、统计有效 tokens、词表和三组模型一致 |
| C03 | 四卡原生 DDP FP32 | 同 global batch 对照、每 Rank 参数/梯度/完整 optimizer state 一致；裁剪、LR、step 次数正确，无挂起 |
| C04 | 四卡 BF16 AMP | 数值对照、dtype、optimizer state 一致、无 NaN/Inf，记录 TF32；容差事先确定 |
| C05 | 四卡 Strict Resume | 同拓扑重启；样本、RNG、LR、模型及 optimizer 在约定容差内一致 |
| C06 | DDP checkpoint 推理 | Step05 实际加载正确 checkpoint 与 tokenizer 并生成 |
| C07 | FlashAttention / Native GQA | 确认实际 kernel、前后数值误差、速度及显存 |
| C08 | torch.compile | 用户 Windows 仅此项因 TritonMissing 未验收（最终 deselected）；云端必须实际运行通过，预热后计时，参数身份与 checkpoint 兼容，记录重编译 |
| C09 | Fused AdamW / BF16 residual / bucket view | 逐项验证数值、速度、显存；不默认加速 |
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

- [ ] B06.10–12 必要代码完成，锁定环境本地回归通过；未执行的 CPU 多进程测试有明确替代证据或待云端补验记录。
- [ ] B07-A 与 Cloud Readiness 完成，代码基准可追溯。
- [ ] B07-B C01–C06、C12–C13 通过；计划启用的可选优化通过 C07–C11 对应检查，未启用项明确记录为不适用。
- [ ] 三组实验正式配置、Token 预算、成本与质量目标已冻结并获确认。

若出现 OOM、NaN/Inf、恢复不一致或成本超预算，先定位并调整候选配置，再复验；不直接开启未实现的 FSDP/ZeRO/TP/PP。全部必要项满足后才启动 B08。

B06.11 新监控：C12 补充 CSV 全局 Token/最慢 Rank 窗口吞吐/峰值显存核对；如启用 WandB，另验真实 SDK/认证或 offline、恢复分 session、CSV 作为原始记录。


B06.12 补充：执行 `uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb01_model_configs.py Test/test_phase_B/test_phaseb08_experiment_runner.py -v`，再执行 `uv run --no-sync python -m pytest Test -q -rs`。Triton 不可用时 CUDA compile 测试会 skip；C08 云端必须真实运行 `uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb04_mixed_precision.py -k test_cuda_compile_preserves_parameter_identity -v -rs` 并得到 `1 passed`。B07-A 验证真实小语料和真实 Tokenizer 推理；B07-B 后冻结正式候选（EXP001 预算、其余候选预算、数据路径及特殊 Token 协议）。


## 当前合并补丁的附加验收（2026-11-26）

| ID | 验收项 | 状态/条件 |
|---|---|---|
| H01 | 整数配置和日志开关 | 新专项回归；用户锁定环境复验 |
| H02 | Retention / Tokenizer 快照 / Manifest / 主动暂停 | 新专项回归；确认 checkpoint 数量、恢复及运行状态 |
| H03 | Rank 0 异常传播 | CPU Gloo 故障注入；云端 NCCL 仍待验证 |
| H04 | 真实小语料 BPE → Dataset → 暂停 → 独立进程恢复 → 推理 | 本地待执行；不把合成 Token 数据测试当作真实 Tokenizer 验收 |
| H05 | 审计、原始文件 SHA、独立评估集、训练有效数据量 | 正式语料确定后执行；精确全文重复检查不是完整污染审计 |
| H06 | Cloud Readiness | `workflow07` 预算/磁盘/环境预检；不得替代真实 Pilot |
| H07 | 锁定环境全量 pytest | `uv run --no-sync python -m pytest Test -q -rs`；Triton skip 仍必须在云端实际通过 |

[完整执行步骤与 Go/No-Go](Phase_B_Base_Model_Scaling/B07_local_pilot_and_cloud_readiness.md)。不要求本地执行真实多 GPU 测试。

本次交付证据：较广 CPU 回归 135 passed / 3 skipped / 3 errors（旧数据 fixture 缺 tiktoken）；最终受影响模块复测 59 passed / 1 skipped（真实 tokenizer Pilot 缺 tiktoken）。详见 Development_Log；不是两个不重叠的测试集合，也不是锁定环境全量通过。
