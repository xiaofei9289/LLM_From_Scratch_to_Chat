# B06.10 — Distributed Optimizer Semantics

> 基准：`LLM_From_Scratch_to_Chat_20261126_094344.zip`。2026-11-26。
> 状态：专项验证代码已交付，Linux CPU 专项通过；用户锁定环境回归、真实四卡 NCCL 与可选性能路径仍待验收。

## 1. 为什么需要这个阶段？

Phase A 已完成单设备 Muon + AdamW。B06.3 引入 Native DDP，B06.3.1 引入 BF16 AMP，B06.4 支持分布式续训。这些变化不应该改变 optimizer 的更新语义。B06.10 不是重新实现优化器，而是证明这些模块组合之后仍然按照预期顺序工作。

选择方案 B：保留生产代码，新增专项测试并扩展现有 DDP Workflow；不新增 DistributedOptimizer，不引入 ZeRO、FSDP、TP、PP，也不改变三组候选配置。

## 2. 参数分组与 Weight Tying

`pipeline03_optimizer.py` 按参数对象身份分组：Transformer Blocks 内 Linear Weight 归 Muon；其余二维及以上参数归 AdamW decay；其余参数归 AdamW no_decay。`requires_grad=False` 的参数排除。绑定的 embedding 与 lm_head 指向同一个 Parameter，只应加入一次。

必须满足：Muon 与 AdamW 参数集合交集为空，并集等于全部可训练参数；参数列表没有重复项。专项测试同时覆盖 tied/untied 与冻结参数。

## 3. 一个 Global Step 的因果关系

```mermaid
flowchart TD
    A[Zero Grad] --> B[Micro Batch Forward / Loss]
    B --> C[Loss 除以累积次数 A 后 Backward]
    C --> D{最后一个 Micro Batch?}
    D -->|否| B
    D -->|是| E[DDP 同步累积梯度]
    E --> F[计算全模型 L2 Norm 并裁剪]
    F --> G[按当前 Global Step 更新两组 LR]
    G --> H[AdamW 与 Muon 各更新一次]
    H --> I[Global Step 加一]
```

对于等长、等权样本，设 DP 数量 D、累积次数 A、每个 micro batch 平均梯度 g(r,a)，DDP 最终得到 `g = sum(g(r,a))/(D*A)`。`no_sync()` 同时包裹前 A-1 次 forward/backward；最后一次 backward 同步。不能在每次 micro batch 或各 rank 独立梯度还未同步时裁剪，因为裁剪是非线性运算，通常 `clip(mean(g)) != mean(clip(g))`。

全局梯度范数是同一模型所有参数梯度的 L2 norm。Native DDP 同步后每个 Rank 有一份完整梯度，因此无需再次对各 Rank 的 norm 求和（那会重复计算）。记录的 `grad_norm` 是裁剪前范数；实际更新使用 `g * min(1, grad_clip/(norm+1e-6))`。当前微型验证刻意设 `grad_clip=0.05`，确保真正触发裁剪。

## 4. Scheduler 与优化器状态

学习率按更新前的 zero-based `global_step` 计算；同一 optimizer 的各 param group LR 相同，两个 optimizer 分别使用自己的基础 LR。单设备专项设置 4 步、warmup=2、min_lr_ratio=0.1，参考乘数明确为 `[0.5, 1.0, 0.55, 0.1]`，不依赖项目 scheduler 生成参考值。通过 step pre-hook 捕获真实更新次数、LR 和裁剪后梯度。

AdamW 保存 step、一阶矩和二阶矩，Muon 保存 momentum 等状态；验证直接检查完整 state_dict（包括 param_groups 元数据）。DDP 各 Rank 持有完整模型和完整优化器状态，不分片；相同梯度、状态和更新规则应得到相同参数。在同一微型 DP 组内要求参数、梯度与状态数值完全一致；跨单设备参考与 DDP 的不同归约顺序允许已定义容差。BF16 AMP 不将 FP32 主权重和持久浮点优化器状态整体转为 BF16，也不使用 GradScaler。Muon 内部临时算子精度属于 PyTorch 实现细节，不能据此宣称每个计算都为 FP32。

## 5. 实现与验证文件

| 文件 | 职责 |
|---|---|
| `Test/test_phase_B/test_phaseb06_distributed_optimizer.py` | 参数覆盖/冻结/绑定；FP32、BF16 四步独立手工更新参考；状态比较器反例 |
| `Workflows/Phase_B_Base_Model_Scaling/workflow01_verify_ddp.py` | 复用同 global batch 对照、no_sync 检查；增加裁剪、LR、次数、同组梯度/参数/完整优化器状态 |
| `Test/test_phase_B/test_phaseb03_ddp.py` | CPU Gloo FP32 与 BF16 + bucket view 的真实双进程 Workflow |

手工参考沿用同一个 GPT、损失及 PyTorch optimizer（验证更新编排而不是重新证明 optimizer 算法）；不调用 Trainer 或 Scheduler 构造参考更新。微型 Workflow 的 `all_gather_object` 只用于比较 CPU 化的小状态，不进入正式训练循环，避免正式模型逐步全量传输。

已有 B06.4 resume 测试继续复用，不另建重复 checkpoint 测试。生产 `pipeline03/04/05/07/08`、配置、依赖均未修改。

## 6. 本地与云端运行方式

```powershell
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb06_distributed_optimizer.py -v
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb03_ddp.py -k native_ddp -v
uv run --no-sync python -m pytest Test -q
```

第二条仅 CPU Gloo 双进程，不要求多 GPU；不支持时记录原因并留到云端补验。第三条含 CPU 多进程测试，缺依赖或失败不可记成通过。

```bash
# 仅 B07-B 云端执行；不是正式训练
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda
uv run --no-sync torchrun --standalone --nproc-per-node=4 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cuda --precision bf16
```

可选 bucket view 与 BF16 梯度通信在 CUDA/NCCL 下分别验收；微型模型状态一致性不代表实际 561M 模型吞吐或容量达标。若 GPU 数值不一致，保留日志并定位误差来源，不静默放宽容差。

## 7. 本轮实际结果与下一步

Linux Python 3.13.5 / PyTorch 2.10.0+cpu：最终单设备专项 5 passed；扩展 Native DDP CPU Gloo 测试 2 passed、4 deselected（FP32 与 BF16 + bucket view）。全量收集因缺 tiktoken 中断（163 collected, 3 errors）；非项目锁定 PyTorch 环境。真实 GPU 未运行。用户本地合并与回归尚待确认。Phase B 全部及 Phase A Model/Training 回归 99 passed, 2 skipped；最终加强版专项另行 5 项复测，不累加计数。更广回归记录见 [开发日志](../../Development_Log.md)。

L1 已交付；L2 有上述环境的专项证据，锁定环境验收仍待完成；L3/L4 全部留到 B07-B。下一步 B06.11 监控与可观测性，不需要先租用多卡。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)

## 用户本地最终验收（2026-11-26）

用户 Windows 单设备 5 passed，CPU Gloo 专项连续两次 2 passed；最终回归 177 passed, 1 deselected in 169.48s。唯一排除项为 CUDA Compile（TritonMissing），非 B06.10 语义失败；云端待验收。
