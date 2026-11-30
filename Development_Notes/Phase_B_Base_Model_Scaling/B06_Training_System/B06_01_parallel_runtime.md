# B06.1 — Parallel Runtime & DeviceMesh

> **2026-11-30 Stage04 候选设计更新：** 现行维护路径改为 DDP Only，移除 DeviceMesh 与三维并行规划。旧拓扑字段仅保留在历史配置/Checkpoint 兼容协议，TP/PP/FSDP/ZeRO 不可执行。验证入口改为 `python -m Workflows.Phase_B_Base_Model_Scaling.workflow00_verify_ddp_runtime --device cpu`（多进程使用 torchrun）。引入共享 BaseTrainer，保留 Pretraining/SFT 独立 train_step。以下历史设计与验收结论不覆盖、不重跑；新候选仍待 MacBook/GPU 验收。


> 基准：`LLM_From_Scratch_to_Chat_20261126_092134.zip` + `Structure_Refactoring_092134_patch.zip`（参考合并版本，用户本地是否已应用尚未确认）。整理日期：2026-11-26。
> 本文是源码与既有设计记录的整理，不是本次重新执行测试。真实多 GPU / NCCL 验收延后至 B07-B。

**状态：已实现；云端多卡验收待完成**

## 1. 为什么需要这一阶段？

Phase A 的训练入口只需要选择一台设备。四卡训练则需要回答：启动了多少个进程？每个进程负责哪张卡？哪些进程属于同一个数据并行组？不先建立一致的运行环境，就无法可靠地划分数据、同步梯度或者保存训练状态。

## 2. 设计逻辑

```mermaid
flowchart TD
    A[torchrun 启动进程] --> B[读取 WORLD_SIZE / RANK / LOCAL_RANK]
    B --> C[ParallelConfig 计算 DP PP TP]
    C --> D[绑定本进程设备]
    D --> E{World Size 大于 1?}
    E -->|是| F[初始化 NCCL 或 Gloo]
    F --> G[创建 DeviceMesh 与通信组]
    E -->|否| H[保持普通单设备]
    G --> I[ParallelRuntime]
    H --> I
    I --> J[采样 / DDP / 训练]
    J --> K[清理 Process Group]
```

`world_size = DP × PP × TP`。当前四卡方案为 `(4, 1, 1)`；DP=4 表示四份完整模型，TP=PP=1 表示没有模型切分。比如 rank 2 对应坐标 `(2,0,0)`。`DeviceMesh` 只组织通信关系，不会自动切分模型或启用 FSDP。

## 3. 代码职责

| 文件 | 职责 |
|---|---|
| `Step04_training_pipeline/pipeline09_parallelism/parallel01_configure.py` | 拓扑、坐标、全局 batch 与累积关系；预留模型切分整除校验 |
| `parallel02_runtime.py`（同目录） | 从环境读取 rank，选择设备、初始化 Process Group / DeviceMesh、清理 |
| `parallel03_data_parallel.py`（同目录） | 拒绝未实现后端；原生 DDP 包装 |
| `Step04_training_pipeline/pipeline08_pretrain.py` | 将拓扑和运行环境连接到训练入口 |

单设备不建立 mesh；CUDA 多进程选择 NCCL，CPU 多进程选择 Gloo。当前 `require_ddp` 明确拒绝 TP/PP 或非 DDP 策略。预留坐标和约束不等于已经实现三维并行。

## 4. 验证与产物

本地：`uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb02_parallel_foundation.py -v`，检查坐标、非法布局、GQA 整除约束和配置加载。`workflow00_verify_parallel_mesh.py` 是 mesh 验证入口。真实设备绑定与通信组需云端重验；不把 CPU Gloo 当作 NCCL 通过。

本阶段产物是统一的 Runtime、DP rank 与通信组，为 B06.2 数据划分和 B06.3 DDP 提供输入。

## 相关资料

- [B06 总体设计](../B06_training_configuration.md)
- [开发日志](../../Development_Log.md)
- [待验收清单](../../Pending_Verification.md)


## 2026-11-27 — B06.14 训练可复现性（本轮增量）

每 Rank 在 `initialize_parallel` 前段应用 `configure_deterministic_runtime`，设置 cuBLAS workspace、TF32、cuDNN benchmark 和严格确定性算法；CUDA 已初始化且环境不符时拒绝。Manifest 记录实际策略。 详见 [B06.14](B06_14_training_reproducibility.md)。
