# B06.12 — Training Configuration & Workflow

> 基准：`LLM_From_Scratch_to_Chat_20261126_094344.zip` + B06.10 + B06.11 交付补丁。B06.11 用户本地最终合并和回归未确认；当前为 B06.12 交付，非正式训练验收。

## 1. 前因后果与设计目标

B06.1–4 完成 DDP、数据分配、混合精度和恢复，B06.10 验证优化器语义，B06.11 提供训练指标。仍缺一个把模型、训练、拓扑、数据版本、预算和产物绑定在一起的统一入口。否则每次手工启动容易产生无法比较的实验。

```mermaid
flowchart TD
    A[Experiment YAML] --> B[Config Loader]
    B --> C[Model / Training / Parallel Config]
    B --> D[Token Budget]
    C --> E[Experiment Runner]
    D --> E
    E --> F[run_pretraining]
    F --> G[校验数据及词表 / 构建模型 / 恢复]
    G --> H[Rank 0 写 Resolved Config / Manifest]
    H --> I[Trainer + Monitor]
    I --> J[Checkpoint / CSV]
```

不引入 Hydra、Lightning、Accelerate 等框架。复用 PyYAML、argparse、pathlib、json 和已实现的 Trainer、Checkpoint、Monitor。仅为 `run_pretraining` 增加可选 `on_ready`，旧调用保持兼容；实际模型与指纹由训练入口生成一次，Rank 0 写入，失败通知其余 Rank。

## 2. 预算语义

`global_batch_size = micro_batch_size × gradient_accumulation_steps × DP`。

`tokens_per_step = global_batch_size × context_length`，按预训练等长、全有效目标位置计数。训练量不是独立语料 token 数，循环采样可能重复。

正式模式以 `budget.target_tokens` 为权威，向上取整到完整 Step：`max_steps = ceil(target_tokens / tokens_per_step)`；`warmup_steps = floor(max_steps × budget.warmup_ratio)`。训练计划 token 数可能超过目标，但不足一整个 step。`training.max_steps` / `warmup_steps` 留 null，不重复维护两个权威输入。

| 实验 | 四卡 micro / accumulation | Context | Tokens/Step | 候选 Target Tokens | Max Steps | Warmup |
|---|---|---:|---:|---:|---:|---:|
| EXP001 | 8 / 4 | 512 | 65,536 | 待定 | 待定 | 待定 |
| EXP002 | 8 / 8 | 2048 | 524,288 | 3,711,959,040 | 7,080 | 354 |
| EXP003 | 4 / 16 | 2048 | 524,288 | 11,219,763,200 | 21,400 | 1,070 |

以上为原候选四卡更新步数换算结果，不增加训练预算，也没有冻结正式值。5% warmup 保留 EXP002/003 原候选比例，EXP001 为待确认候选比例。正式模式要求实际 WORLD_SIZE 等于预算中的 world_size（当前 4）。Pilot 使用显式 `--pilot-steps`、`--pilot-warmup`（默认 0），不继承正式 Token Budget；切换 DP 不会自动保持 Global Batch。`--world-size` 只允许 dry-run 使用。

## 3. 命令与路径

从项目根目录执行，所有相对路径以当前工作目录为准。先确认 B06.11 本地补丁已应用。

仅解析四卡候选（无需 GPU/数据；不创建任何输出）：

```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment --config Experiment_Settings/pretraining_configures/exp002_nanochat_185m.yaml --mode formal --run-id plan --world-size 4 --dry-run
```

本地 Pilot dry-run（不使用候选正式步数）：

```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment --config Experiment_Settings/pretraining_configures/exp001_minimind_104m.yaml --mode pilot --run-id local_pilot_01 --pilot-steps 10 --pilot-warmup 1 --device cpu --dry-run
```

实际运行前准备与该模型 vocab/context 一致的数据；下面的路径仅为示例，不能照搬不存在的目录。建议 B07-A 采用另建小模型 YAML，而非在 CPU 上训练 104M 候选模型。

```powershell
uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment --config path/to/pilot.yaml --mode pilot --run-id local_pilot_01 --pilot-steps 10 --pilot-warmup 1 --device cpu --corpus-dir path/to/prepared_dataset --tokenizer-path path/to/tokenizer.json
```

实际正式训练要求 `--mode formal --confirm-formal`，确认参数只表示调用者已完成云端验收和配置冻结，不会自动检验审批。未经 B07-B 不执行。正式数据路径缺失、EXP001 预算为空、拓扑不匹配均拒绝启动。正式前可继续使用 Pilot 模式开展云端短时测试。

## 4. 产物和恢复

```text
outputs/experiments/<experiment_name>/<run_id>/
├── resolved_config.yaml
├── experiment_manifest.json
└── checkpoints/
    ├── training_metrics.csv
    └── checkpoint_step_N.pt
```

- `resolved_config.yaml`：实际 dataclass 配置、绝对路径、预算、运行模式、DP/TP/PP；新 Run 独立目录，拒绝覆盖。
- `experiment_manifest.json`：实验身份、原 YAML 路径、预算、各 session 启动时间、起始 step、数据/词表指纹、模型参数量、设备与 backend、软件版本、Git commit/dirty（非 Git 环境为 null）。只记录 Rank 0 设备信息，不是完整多 GPU 拓扑。Git dirty 只提供证据，不代表代码已冻结。
- Checkpoint 和 CSV 沿用现有 Trainer/Monitor，不重复序列化。记录在训练前产生，表示 session 已启动而非训练成功。
- 严格恢复：使用原配置、原 run ID、原模式和预算/步数/路径，额外指定 `--resume <本 Run 最新 checkpoint>`；先比较 resolved config，然后由原有 checkpoint loader 校验模型、优化器、数据与 RNG。禁止从其他 Run 或旧 checkpoint 回滚，避免留下更高步数旧分支产物。现有底层 `run_pretraining` 的恢复接口不变。完成计划的 checkpoint 不需要再续训。不要同时启动两个进程组写同一 Run；不提供并发续训锁。启动失败但目录已生成时保留现场，使用新 Run ID 或人工检查后恢复。
- B06.11 CSV 日志仍按 checkpoint 步数回滚；可选 WandB 保持独立 session。

## 5. 验证

新增预算参数化测试、合成 Dataset 真实训练/中断恢复及 CLI CPU Gloo 测试。合成词表仅用于训练身份测试，不代表真实 BPE 编码或推理验收。CUDA compile 测试缺少可用 Triton 时明确 skip；云端单独执行该测试并要求实际 `1 passed`，skip 不算通过。无新增依赖。

```powershell
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb01_model_configs.py Test/test_phase_B/test_phaseb08_experiment_runner.py -v
uv run --no-sync python -m pytest Test -q -rs
```

B07-A 必须通过真实小语料的 Tokenizer → Dataset → Train → Resume → Inference 加载；本次仅验证训练编排，不替代 B07-A。真实四卡、CUDA compile、显存吞吐、预算成本与质量门槛仍由 B07-B 验收，之后冻结 B08 参数。

实际本轮结果：Linux Python 3.13.5 / PyTorch 2.10.0+cpu，专项 `10 passed in 10.65s`，Phase B + Phase A Model/Training `109 passed, 2 skipped in 65.72s`（专项已包含在 109 中）；全量收集因缺 tiktoken 出现 3 errors，环境也缺 pyarrow。非项目锁定环境，不代替本地复验。无 CUDA，未实际执行 Triton skip 分支、CUDA 编译或 NCCL。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)
- [特殊 Token 协议](../../References/Special_Token_Protocol.md)


## 113445 合并交付补充

增加词表快照、Manifest 状态、数据统计、Pilot 主动暂停与准备目录链接。 详见 [B06 Final Hardening](B06_13_final_hardening.md) 和 [B07 手册](../B07_local_pilot_and_cloud_readiness.md)。原历史测试证据保持不变。
