# B06.2 — DP-aware Data Sampling

> 基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip` + `Structure_Refactoring_092134_patch.zip`（参考合并版本，用户本地是否已应用尚未确认）。整理日期：2026-11-26。
> 本文是源码与既有设计记录的整理，不是本次重新执行测试。真实多 GPU / NCCL 验收延后至 B07-B。

**状态：已实现；云端多卡验收待完成**

## 1. 问题与目标

每个 Rank 如果读取完全相同的 Batch，虽然可以同步梯度，却不能得到预期的数据并行有效 Batch。需要在原有循环采样器基础上，让每个 DP Rank 读取统一样本序列中自己的连续片段，并在续训时准确恢复位置。

## 2. 从全局样本序列到每卡 Batch

```mermaid
flowchart TD
    A[固定 Dataset 样本顺序] --> B[全局采样位置 p]
    B --> C[按 DP rank 偏移 r × B]
    C --> D[取 B 个样本并对 N 取模]
    D --> E[各 Rank Micro Batch]
    E --> F[全局位置加 B × DP]
    F --> B
```

令 N=样本总数，B=每 Rank micro batch，D=DP size，r=DP rank。每次读取的索引为 `(p + r*B + i) % N`，其中 i=0…B-1；下一轮 `p += B*D`。

例：D=4、B=2、N 足够大。

| Micro step | Rank 0 | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|---|
| 0 | 0,1 | 2,3 | 4,5 | 6,7 |
| 1 | 8,9 | 10,11 | 12,13 | 14,15 |

若累积 A=4 次，每次参数更新消费全局 32 个样本。全局 Batch = B×A×D。固定 context 长度 L 且目标位置都有效时，Tokens/step = B×A×D×L。循环边界允许按取模重复；不能声称任意小 Dataset 都无重复。TP/PP 同一模型副本应共享 DP rank 的样本，但当前没有实现 TP/PP 训练。

## 3. 实现与恢复关系

`Step02_data/data06_data_loader.py` 中 `InfiniteCyclicBatchSampler` 支持 rank、world_size、start_position；`build_cyclic_dataloader` 使用独立 Generator，避免创建 DataLoader 迭代器时消耗模型 RNG。`pipeline08_pretrain.py` 传入 DP rank/size，Trainer 检查 batch 与拓扑匹配。

续训从已完成的 Global Step 推导 `start_position = step × A × B × D`。不保存可能因预取而提前的 sampler 游标。这个设计依赖固定 Dataset 顺序和确定性数据读取，不承诺随机数据增强下严格恢复。

## 4. 验证

`Test/test_phase_B/test_phaseb02_parallel_foundation.py` 包含不同 DP size 的采样和模型并行同组样本测试；DDP 训练入口及 resume 测试覆盖连接行为。真实四卡需核对每 Rank 样本 ID 与全局 Token 预算。

输出：可重建的全局数据进度，以及每 Rank 的独立 micro batch，供 B06.3 和 B06.4 使用。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)
