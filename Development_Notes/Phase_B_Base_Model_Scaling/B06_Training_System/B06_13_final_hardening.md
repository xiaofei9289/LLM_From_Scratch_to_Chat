# B06 Final Hardening — 训练系统收尾

> 基准：113445.zip；维护性收尾，不改变 B06.1–12 的阶段编号及模型算法。本文件的 13 为笔记顺序。

## 为什么需要收尾
长程训练的主要风险不只是数值错误，还包括磁盘占满、配置无效、Rank 0 异常、训练词表丢失及恢复时产物混乱。此前小模型回归不能自动证明这些场景安全。

## 1. Checkpoint 保留策略
- `TrainingConfig.keep_last_n_checkpoints=None` 保留历史行为；三组正式 YAML 设置 3。
- 现有原子保存成功、所有 Rank 收到成功通知之后，再由 Rank 0 调用 `prune_checkpoints`。按文件名中的整数步数排序，不按字符串排序。
- 仅清理标准 `checkpoint_step_<整数>.pt` 文件，不删除手动命名产物、临时文件及符号链接。最终 checkpoint 属于最近 N 份，不额外保留里程碑。需要里程碑时手工复制到独立目录。
- 失败不能自动清理未完成 `.tmp`，也不保证磁盘永不占满；预估原子保存需要 N+1 份空间，并实测文件大小。

## 2. 配置校验
离散计数必须为正整数，不能把 Python bool 视为 int。训练、模型维度、并行拓扑及预算解析处保留轻量 dataclass 检查。训练预算仍以 target_tokens 为准，Pilot 以显式步数为准。

## 3. Rank 0 与监控
复用 PyTorch `broadcast_object_list`：所有 Rank 共同进入日志窗口、评估、监控初始化/关闭或保留策略边界。Rank 0 执行写入/评估，失败时所有 Rank 收到异常。普通异常退出不额外发起 collective。不开启每 micro batch 的监控通信。进程被强杀、网络断开、CUDA/NCCL 故障仍依赖 torchrun/运行时超时处理；非所有异常都保证即时传播。

CSV、WandB 独立控制；本次选 fail-fast，而不是吞掉 WandB 服务异常。正式基线优先 CSV，WandB 默认关闭。不重新实现日志库。

## 4. 实验身份与可恢复性
Run 初始化在实际 Dataset、Tokenizer 和 Checkpoint 校验后进行。归档实际校验字节的 tokenizer.json；恢复优先用快照，仍验证指纹。旧 run 若没有新保留字段，按 None 兼容；改变已冻结的 resolved config 会被拒绝。数据仍存于版本目录，不能删除。记录实际语料/样本数、可用训练 Token 与计划 Token 比例。Manifest session 状态包括 running/paused/completed/failed；SIGKILL 或磁盘写失败仍可能只保留 running，需结合 checkpoint 和日志判断。

## 5. 主动暂停
`--stop-after-step` 仅用于 Pilot。必须 `start_step < stop_after_step < max_steps`；计划总步数和 LR 不变，到暂停步原子保存，进程正常退出并记录 paused。再启动同一 run、相同计划、最新 checkpoint，恢复后训练至原计划终点。不能用先训练 2 步再把 max_steps 改成 4 的方式替代严格续训。

## 6. 边界
不修改 BPE、Dataset 核心、GPT forward、Optimizer、Scheduler、Loss 或 Inference 算法。每 step loss all_reduce 的性能、数据 NumPy 向量化、大规模 BPE 性能、可选 Hugging Face Hub 下载仍需真实数据与 GPU 证据；不提前重构。
