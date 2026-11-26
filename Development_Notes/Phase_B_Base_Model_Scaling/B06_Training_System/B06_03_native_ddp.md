# B06.3 — Native DDP

> 基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip` + `Structure_Refactoring_092134_patch.zip`（参考合并版本，用户本地是否已应用尚未确认）。整理日期：2026-11-26。
> 本文是源码与既有设计记录的整理，不是本次重新执行测试。真实多 GPU / NCCL 验收延后至 B07-B。

**状态：已实现；历史 CPU 双进程验证有记录；NCCL 待验收**

## 1. 为什么需要 DDP？

数据分开后，各 Rank 的梯度由不同样本产生，若直接更新，本来相同的模型将逐步分化。因此需要在每个 Optimizer Step 前同步梯度，使四个完整模型执行等价的更新。

## 2. 完整训练链路

```mermaid
flowchart TD
    A[每 Rank 完整 GPT] --> B[DP-aware Micro Batch]
    B --> C[Forward / Cross Entropy]
    C --> D[Loss 除以 accumulation steps]
    D --> E[Backward]
    E --> F{最后一次 Micro Batch?}
    F -->|否 no_sync| B
    F -->|是| G[DDP 梯度同步]
    G --> H[Gradient Clipping]
    H --> I[按 Global Step 调整 LR]
    I --> J[AdamW 与 Muon step]
    J --> K[Global Step + 1 / Loss 跨 Rank 归约]
```

每 Rank 累积 A 次 micro batch：前 A-1 次在 `no_sync()` 中完成 forward 与 backward，最后一次正常同步。同步与反传可重叠，实际通信不是必然等到全部 backward 结束后才启动；但 optimizer step 必须看到最终同步后的梯度。

固定长度、无 padding、每 Rank 同批量时，loss/A 加上 DDP 的梯度平均，等价于全局 batch 的平均梯度（浮点归约顺序可能不同）。梯度裁剪应在同步之后进行；完整复制的 DDP 不需要再将各 Rank 相同的梯度范数求和。

## 3. 当前实现

- `parallel03_data_parallel.py`：原生 DDP，DP group，CUDA device_ids，`broadcast_buffers=False`（现有 RoPE buffer 确定性）；单设备直接返回原模型。
- `pipeline08_pretrain.py`：从原始 GPT 构建 Muon + AdamW，训练用包装后的模型。
- `pipeline07_trainer.py`：zero_grad → 累积 → clip → scheduler → optimizer → step；跨 Rank 平均 loss；Rank 0 用原始 GPT 评估。

当前是 DP，不是 FSDP、ZeRO 或 3D 并行；每 Rank 持有完整模型与优化器状态，显存不能合并理解。

## 4. 验证

```bash
uv run --no-sync python -m torch.distributed.run --standalone --nproc-per-node=2 -m Workflows.Phase_B_Base_Model_Scaling.workflow01_verify_ddp --device cpu
```

历史 B06 主文档记录 CPU 双进程对照与相关回归 52 项通过；该数字是历史测试口径，不代表结构补丁后的全量结果。当前 `test_phaseb03_ddp.py` 还覆盖 Memmap 入口、保存恢复及拒绝未实现后端。CPU 多进程可在环境支持时运行；真实 GPU 同步和性能在 B07-B 执行。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)
