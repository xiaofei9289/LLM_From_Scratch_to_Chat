# Step03 — GPT Model Architecture

> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 验收日期：2026-11-25。核心实现依据 `LLM_From_Scratch_to_Chat_20261125_142809.zip`，测试依据后续扩展版 `test_step03_model.py`、`workflow01_verify_model.py` 及 Windows 实际运行日志。Git Commit ID：`4fa0c36`。下述实现顺序依据模块依赖推导，而非真实 Git 提交时间线。

## 1. 阶段目标与输入输出

Step00 提供原始文档，Step01 建立 Tokenizer，Step02 将文档编码并组织成 Training Batch。Step03 定义 Decoder-only GPT 的计算结构，使整数 Token IDs 可以转换为每个位置对词表中各 Token 的预测分数（Logits）。

- 输入：`BaseModelConfig`、`input_ids`，形状 `[B, T]`，类型 `torch.int64`；推理时可以额外传入每层独立的 `KVCache`。
- 中间表示：Embedding、Transformer Block 的隐状态 `[B, T, C]`，其中 `C = d_model`。
- 输出：未经过 Softmax 的 Logits `[B, T, vocab_size]`。
- 职责边界：模型负责计算和参数定义，不负责训练数据下载、Tokenizer 训练、Optimizer、Scheduler、Checkpoint 或 Sampling。Loss 和 Backward 在本阶段仅作为验证工具。KV Cache 的存储和模型计算归 Step03；生成循环、缓存使用策略及 Sampling 归 Step05。
- 独立性：核心模型只需配置和人工 Tensor 即可执行，不依赖真实语料、Step02 或 Step04；真实 Batch 由 Workflow 提供。

## 2. 整体设计逻辑

```mermaid
flowchart TD
    A[Step01 Tokenizer: vocab_size] --> C[BaseModelConfig]
    B[Step02: Input IDs X, shape B x T] --> E[Token Embedding]
    C --> E
    C --> R[共享 RoPE cos/sin buffers]
    E --> S[初始隐状态 x0]
    S --> L[Transformer Block x N]
    R --> L
    K[可选：每层独立 Static KV Cache] <--> L
    L --> F[Final RMSNorm]
    F --> H[LM Head: 可选 Weight Tying]
    E -.共享权重.-> H
    H --> O[Logits: B x T x V]
    O --> P[Step04: Loss / Backward / Optimizer]
    O --> Q[Step05: Sampling / Generation]
```

### 2.1 Model Config 与 Embedding

`BaseModelConfig` 统一管理词表、Context Length、模型宽度、层数、Attention Heads、KV Heads、MLP 类型和可选残差优化。`head_dim = d_model // n_heads`。未指定 `n_kv_heads` 时默认等于 `n_heads`；SwiGLU 默认 `d_ff = 8*d_model//3`，ReLU² 默认 `4*d_model`。这些是当前代码的默认规则，不是对所有模型的统一要求。

配置检查保证维度为正、`d_model` 可被 `n_heads` 整除、Query Heads 可被 KV Heads 整除、`head_dim` 为偶数，以及 MLP 类型、归一化 epsilon、RoPE theta 合法。

Embedding 权重形状 `[V,C]`，按 Token ID 查表，将 `[B,T]` 转为 `[B,T,C]`。当前初始化对 Linear 和 Embedding 使用均值 0、标准差 0.02 的正态分布。启用 `tie_weights` 后，LM Head 与 Embedding 引用同一参数，而不是复制一份数值相同的权重。

### 2.2 RMSNorm 与 RoPE

RMSNorm 对最后一个维度计算：

```text
r = sqrt(mean(x²) + eps)
y = x / r
若 affine=True：y = y * weight
```

计算时先转换 FP32，最后恢复输入 dtype。Transformer Block 及 Final Norm 使用可学习缩放；Q/K Norm 使用 `affine=False`。

RoPE 根据位置和频率预计算 cos/sin，作为不参与训练且不持久化到 state_dict 的 buffers。相邻维度配对进行正角度旋转：

```text
x_even' = x_even * cos - x_odd * sin
x_odd'  = x_even * sin + x_odd * cos
```

整个 GPT 共享一个 RoPE 实例。只旋转 Q、K，不旋转 V；普通 Forward 从位置 0 开始，缓存 Decode 从已缓存长度开始。`start_pos + seq_len` 不得超过配置容量。

### 2.3 Attention 计算

```mermaid
flowchart TD
    X[输入 B x T x C] --> P[Q/K/V Linear Projection]
    P --> H[拆分 Heads 并转置]
    H --> R[Q/K: RoPE]
    R --> N[Q/K: RMSNorm + 可选缩放]
    H --> V[V 保持原值]
    N --> A[可选：追加 K 到 Cache]
    V --> A
    A --> G[按需要 repeat_interleave 扩展 KV Heads]
    N --> S[PyTorch SDPA]
    G --> S
    M[普通因果掩码或 Decode 偏移掩码] --> S
    S --> O[Merge Heads + Output Projection]
```

实际顺序为 Q/K/V 投影 → Head 变换 → Q/K RoPE → Q/K Norm → 可选 Q/K 缩放 → 缓存 K/V（如启用）→ 扩展 KV Heads → SDPA → 合并 Heads → 输出投影。Q/K 同时乘以 `qk_norm_scale`，因此点积会受到该缩放的平方影响。

| 架构 | n_heads | n_kv_heads | KV 重复倍数（示例） |
|---|---:|---:|---:|
| MHA | 4 | 4 | 1 |
| GQA | 4 | 2 | 2 |
| MQA | 4 | 1 | 4 |

当前实现明确重复 K/V 后调用 `torch.nn.functional.scaled_dot_product_attention`，并非直接使用原生 `enable_gqa=True`。不手写生产路径的 Softmax/矩阵乘法，手动计算仅作为测试参考。

标准训练或首次 Prefill 使用 `is_causal=True`；已有历史的单 Token Decode 可以读取所有有效缓存位置；多 Token Decode 则构建绝对位置偏移掩码 `q_pos >= k_pos`，避免本次 Chunk 内未来信息泄漏。

### 2.4 MLP 与 Transformer Block

SwiGLU：`down_proj(silu(gate_proj(x)) * up_proj(x))`。

ReLU²：`down_proj(relu(up_proj(x))²)`。

两种 MLP 都将 `[B,T,C]` 映射回 `[B,T,C]`。通过统一 `MLP` 包装类依据配置选择实现。单个 Block 使用 Pre-Norm：

```text
x = x + Attention(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```

GPT 还支持可选的模型级 `resid_lambdas`（初始化为 1）与 `x0_lambdas`（初始化为 0），在每层 Block 之前分别进行隐状态缩放与初始 Embedding 残差注入。本次真实语料验证中均关闭；扩展自动化测试覆盖开启情形。

### 2.5 Static KV Cache

缓存不是额外训练参数，而是推理时保存的历史 K/V。每层独立建立一个 Cache；首次 append 按实际设备和 dtype 分配 `[B,Hkv,capacity,D]`，随后在新位置原地写入，返回有效前缀视图。

- 缓存的是完成 RoPE、QK Norm 和缩放后的 K，以及 V；在 GQA/MQA 扩展前保存，避免重复存储 KV Heads。
- GPT 在进入所有层前读取共同的 `start_pos`，要求 Cache 数量正确、对象彼此独立且长度一致。
- 缓存只允许在 `eval()` 且梯度禁用时使用；容量不足时抛出异常。超出 Context 的生成策略由 Step05 处理。
- `replicate(num_samples)` 将单样本 Prefill 的有效前缀复制到独立可写的多样本存储，不能用共享的 expand 视图代替。
- 普通训练 Forward 不使用 Cache。模型提供 Logits，不负责选择下一个 Token。

## 3. 技术选型

| 决策 | 当前方案 | 理由与边界 |
|---|---|---|
| 架构 | Decoder-only Transformer | 直接支持因果 Next-Token Prediction |
| Norm | Pre-Norm RMSNorm | 结构简单；归一化内部采用 FP32 |
| 位置编码 | 全模型共享 RoPE | 避免每层重复预计算；支持位置偏移 |
| Attention | PyTorch SDPA + 显式 KV 扩展 | 使用 PyTorch 计算后端，保留可读的 MHA/GQA/MQA 逻辑 |
| FFN | 可选 SwiGLU 或 ReLU² | 通过配置进行架构实验，不复制整套 GPT |
| LM Head | 默认 Weight Tying | 节省重复权重；可关闭 |
| 残差 | 标准残差 + 可选模型级残差优化 | 默认简单结构，保留可选实验能力 |
| Cache | Static KV Cache | 固定容量、原地更新；尚不包含 Paged Attention 或动态请求调度 |

本表描述当前实现的设计取舍，不代表已经实测各架构的训练质量、吞吐量或相对性能。

## 4. 模块职责与实现顺序

| 顺序 | 文件 | 主要接口与职责 |
|---:|---|---|
| 1 | [model00_config.py](../../Step03_model/model00_configure/model00_config.py) | `BaseModelConfig`：配置、默认值与必要校验 |
| 2 | [component01_embedding.py](../../Step03_model/model01_components/component01_embedding.py) | `Embedding`：Token ID 查表 |
| 3 | [component02_norm.py](../../Step03_model/model01_components/component02_norm.py) | `RMSNorm`：归一化与可选 affine |
| 4 | [component03_rope.py](../../Step03_model/model01_components/component03_rope.py) | `RotaryPositionalEmbedding`：旋转与位置缓存 |
| 5 | [component06_kv_cache.py](../../Step03_model/model01_components/component06_kv_cache.py) | `KVCache.append` / `replicate`：单层缓存存储 |
| 6 | [component04_attention.py](../../Step03_model/model01_components/component04_attention.py) | `CausalSelfAttention`：QKV、RoPE、Norm、SDPA |
| 7 | [component05_mlp.py](../../Step03_model/model01_components/component05_mlp.py) | `SwiGLU`、`ReLUSquaredMLP`、`MLP` |
| 8 | [transformer_block.py](../../Step03_model/model02_transformer_blocks/transformer_block.py) | `TransformerBlock`：两个 Pre-Norm 残差子层 |
| 9 | [gpt_model.py](../../Step03_model/model03_GPT_model/gpt_model.py) | `GPT`：组装、初始化、Forward、共享权重与缓存契约 |

Embedding、Norm、RoPE、MLP、KV Cache 中若干模块可以独立开发；以上是推荐阅读顺序。

### 4.1 模块依赖

```mermaid
flowchart TD
    GPT --> CFG[Config]
    GPT --> EMB[Embedding]
    GPT --> N[Norm]
    GPT --> R[RoPE]
    GPT --> B[Transformer Block]
    GPT --> K[KV Cache]
    B --> CFG
    B --> A[Attention]
    B --> M[MLP]
    B --> N
    B --> R
    B --> K
    A --> CFG
    A --> N
    A --> R
    A --> K
    EMB --> CFG
    M --> CFG
```

箭头表示直接依赖关系。没有 Step04 或 Step05 反向依赖进入 Step03 核心。

### 4.2 最小使用示例

```python
import torch
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT

config = BaseModelConfig(vocab_size=32, context_length=8,
                         d_model=32, n_layers=2, n_heads=4,
                         n_kv_heads=2, d_ff=64)
model = GPT(config)
x = torch.randint(0, config.vocab_size, (2, 4))
logits = model(x)
assert logits.shape == (2, 4, 32)
```

该示例用于说明接口，不读取真实数据，不执行训练。本次文档整理未单独运行此示例。

## 5. 测试与验证

### 5.1 Readiness Verification

验证脚本：[workflow01_check_environment.py](../../Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py)

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 3
```

| 环境项目 | 实际值 |
|---|---|
| 系统 | Windows x86_64 |
| 项目目录 | `D:\01_cs336nanochat` |
| Python | 3.12.13 |
| uv | 0.11.32 |
| pytest | 9.2.0 |
| PyTorch | 2.15.0+cu132 |
| NumPy | 2.5.5 |
| PyArrow | 26.0.1 |
| tiktoken | 0.14.0 |
| regex | 2026.11.19 |
| requests | 2.34.2 |

| 检查 | 通过数量 |
|---|---:|
| Environment | 21/21 |
| Step00 Imports | 4/4 |
| Step01 Imports | 5/5 |
| Step02 Imports（新版文件名） | 8/8 |
| Step03 Imports | 9/9 |
| Total | 47/47 |

实际终端结果：`Readiness Verification: PASSED`。这确认了重命名后模块可导入，但不等于重新执行 Step02 全部测试。

### 5.2 Automated Tests（基础 + 扩展）

测试文件：[test_step03_model.py](../../Test/test_phase_A/test_step03_model.py)。最终版保留基础 5 项并新增 25 项；不重复统计基础版。测试主要使用人工 Tensor 与小型模型，不依赖真实语料。

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step03_model.py -v
```

| 测试函数 | 参数化用例数 | 实际结果 |
|---|---:|---|
| test_forward_backward | 2 | PASS |
| test_causal_attention | 1 | PASS |
| test_kv_cache_matches_full_forward | 1 | PASS |
| test_cache_replication | 1 | PASS |
| test_config_defaults | 2 | PASS |
| test_config_invalid | 7 | PASS |
| test_embedding_lookup | 1 | PASS |
| test_rmsnorm_reference | 2 | PASS |
| test_rope_rotation_and_offset | 1 | PASS |
| test_attention_against_manual_reference | 3 | PASS |
| test_mlp_reference | 2 | PASS |
| test_transformer_block_residuals | 1 | PASS |
| test_model_optional_residuals_and_untied_weights | 1 | PASS |
| test_static_cache_storage_and_guards | 1 | PASS |
| test_chunked_cache_decode | 3 | PASS |
| test_model_cache_contract | 1 | PASS |
| 总计 | 30 | 30/30 PASS |

实际 Windows 日志：`30 passed in 2.30s`。测试覆盖数学参考值、形状、因果性、梯度、共享权重、可选残差、缓存容量/复制及多 Token Decode；不等价于所有精度和设备的全覆盖。

### 5.3 Functional Verification

验证脚本：[workflow01_verify_model.py](../../Workflows/Phase_A_Base_Pipeline/step03_model/workflow01_verify_model.py)

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step03_model.workflow01_verify_model
```

默认同时验证 CPU 和 CUDA；仅验证 CPU 可显式传 `--device cpu`，该模式不是本次完整双设备验收的替代结果。

本阶段直接复用已验收的 WikiText-2 数据：

- Tokenizer：`outputs/verification/step01/tokenizer.json`。
- Dataset：`outputs/verification/step02/v002`，要求 `_SUCCESS` 存在。
- SHA-256：`cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e`。
- Train：1,000 文档、183,024 Tokens、1,429 Samples；Val：100 文档、18,809 Tokens、146 Samples。
- 每个 split 只读取首个 Batch；X/Y 均为 `[4,128]`、`torch.int64`，检查范围、错位及数据身份。
- 不重建数据、不重新训练 Tokenizer、不创建 Optimizer、不保存模型 Checkpoint。

#### 实际模型配置

| 参数 | 值 |
|---|---:|
| vocab_size | 1024 |
| context_length | 128 |
| batch_size | 4 |
| d_model | 64 |
| n_layers | 2 |
| n_heads / n_kv_heads | 4 / 2 |
| head_dim | 16 |
| d_ff | 128 |
| mlp_type | swiglu |
| qk_norm_scale | 1.0 |
| norm_eps | 1e-5 |
| rope_theta | 10000.0 |
| tie_weights | True |
| use_residual_scaling | False |
| use_embedding_residual | False |
| seed | 42 |
| dtype | FP32 |
| GPU | NVIDIA GeForce RTX 3060 Ti |

参数量可由配置推导：Embedding 65,536；每层 Attention 12,288、SwiGLU 24,576、两个 RMSNorm 共 128，两个 Block 共 73,984；Final RMSNorm 64。LM Head 共享 Embedding，不额外计数，总计 139,584。

#### 实际检查结果

| 上游产物检查 | 结果 |
|---|---|
| Step01 verified tokenizer identity and contiguous vocabulary | PASS |
| Published dataset and both tokenizer fingerprints | PASS |
| train: accepted dataset counts and valid next-token batch | PASS |
| val: accepted dataset counts and valid next-token batch | PASS |

| 模型功能检查 | CPU | CUDA |
|---|---|---|
| Training logits: shape, dtype, device and finite values | PASS | PASS |
| Cross-entropy: finite scalar and reference agreement | PASS | PASS |
| Backward: every parameter has finite gradient; nonzero global norm | PASS | PASS |
| Backward does not update parameters | PASS | PASS |
| Validation logits and loss are finite | PASS | PASS |
| Cached prefill + single/chunk decode matches full forward | PASS | PASS |
| All layer caches: length, storage shape, dtype and device | PASS | PASS |

| 实测指标 | CPU | CUDA |
|---|---:|---:|
| Parameters | 139,584 | 139,584 |
| Train Loss | 6.923357 | 6.923357 |
| Gradient Norm | 0.806937 | 0.806937 |
| Validation Loss（未训练） | 6.945240 | 6.945240 |
| Cache / Full Forward max abs diff | 3.5762787e-07 | 3.5762787e-07 |
| 每层单个 K 或 V Shape | [4,2,128,16] | [4,2,128,16] |
| Cache length | 128 | 128 |

实际终端汇总：

```text
Checks: 18/18 passed
Elapsed: 0.62s
Functional Verification: PASSED
```

### 5.4 验收结果分析

- Logits 形状为 `[4,128,1024]`。PyTorch Cross-Entropy 与独立参考 `logsumexp(logits) - target_logit` 的平均值一致。
- 均匀预测的交叉熵为 `ln(1024) ≈ 6.931472`，与实际初始 Loss 接近。模型尚未经过参数更新，不据此判断生成质量。
- 每个参数都有有限梯度，整体 Gradient Norm 非零；Backward 后逐参数与原值完全相同。这表明梯度计算正常，但并未执行模型学习。
- 缓存路径按 64 Token Prefill + 1 Token Decode + 63 Token Chunked Decode 执行，拼接全部 Logits 与完整 Forward 比较（rtol=1e-3，atol=1e-4）。实测最大绝对误差约 3.58e-7，符合本次测试容差。
- 每层 K/V 均在容量 128 时通过 Shape、有效长度、dtype、device 检查。当前两层共四个 K/V Tensor，不含其他中间张量时，FP32 Cache 存储量为 262,144 字节（256 KiB）。
- CPU/CUDA 输出指标在日志显示精度下一致；脚本未直接比较两设备的全部权重、Logits 和梯度，因此不宣称逐元素相同或跨设备严格确定性。
- 0.62s 是完整小规模 Workflow 的耗时，并非 CPU/GPU 吞吐量基准，不能据此判断加速比。

## 6. 产物与复验

```text
Test/test_phase_A/test_step03_model.py
Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py
Workflows/Phase_A_Base_Pipeline/step03_model/workflow01_verify_model.py
Development_Notes/Phase_A_Base_Pipeline/Step03_model.md
```

功能验证读取 Step01/Step02 的已发布产物，不产生 Base Model Checkpoint。后续修改模型组件或 Cache 接口，应重新运行上述自动化测试和适用的 Functional Verification。若更换 Tokenizer 或 Dataset，需同步更新验证 Workflow 中固定的验收身份与配置，不应为了通过测试而忽略指纹。

## 7. 阶段性结论

| 验收项目 | 实际结果 |
|---|---:|
| Readiness Verification | 47/47 |
| Automated Tests（基础与扩展） | 30/30 |
| Functional Verification（CPU + CUDA） | 18/18 |
| 累计 | 95/95 |

**验收状态：PASSED。** 归档 Commit：`4fa0c36`。在当前测试覆盖范围内，Step03 可以冻结核心实现，进入 Step04 — Training Pipeline 的阶段性验证。

尚未验证的范围包括：实际规模长序列与显存压力、CUDA 混合精度端到端训练、不同 SDPA 后端的性能/兼容性、分布式训练、参数更新及收敛、严格 Checkpoint 续训、生成质量、超窗缓存策略及多请求调度。这些不属于本次 95 项检查的通过结论。

下一阶段 Step04 需要验证项目 Loss、Optimizer（Muon/AdamW 等适用配置）、Scheduler、Trainer、Evaluator、Checkpoint、参数更新、恢复训练及真实小规模预训练。优先复用现有 `Test/test_phase_A/test_step04_training.py`；根据实际源码扩展 Readiness Check，不修改已验收的核心模型以满足测试。


## 2026-11-29 — Stage03 Architecture Review 与 Minimal Refactor 决策

本节记录后续重构决策，不覆盖上文历史验收日期、Commit、测试结果或历史路径。当前实施输入基准为 `LLM_From_Scratch_to_Chat_20261129_195154.zip`，Snapshot SHA256 `4a760bd17bd037ef8d1ca6aefc126ab90759504ac7be5c5d508995fd1e52c2bf`，Git Commit `fb7c319fb7088113ff8b5986dff03242d42fecef`，Tree `447fbd0f4cac2b2b18014fadf8d6e09f6505324c`。

### 架构决策（冻结）

- QK Norm 固定保留：所有 Attention 的 Q/K 均执行 RMSNorm；`qk_norm_scale` 仅控制归一化后的缩放，不增加 `use_qk_norm` 开关。计算顺序保持 Projection → RoPE → Q/K RMSNorm → Q/K Scale → Cache（如启用）→ KV Head Expansion / Native GQA → SDPA。
- Residual Scaling 保留为可选实验功能，默认关闭；`resid_lambdas` 初始化为 1。
- Embedding Residual 保留为可选实验功能，默认关闭；`x0_lambdas` 初始化为 0。
- SwiGLU 保持默认 MLP；ReLU² 保留为可选 MLP。
- 不移动或删除现有模型组件，不改变 Parameter 名称、`state_dict` 路径、正式实验配置或 Checkpoint 格式。

### Minimal Refactor 范围

1. `BaseModelConfig`：对 `qk_norm_scale`、`norm_eps`、`rope_theta` 执行有限正数及类型检查；对架构布尔选项执行严格 bool 检查。
2. `KVCache`：检查容量、四维浮点 K/V、shape、dtype、device、已有状态及 replicate 参数；所有兼容性检查在写入前完成。
3. `GPT.configure_runtime()`：统一设置非持久化 `native_gqa` 与 `bf16_residual` 运行时选项，不新增 Parameter/Buffer。
4. Pretraining Trainer 与 SFT Trainer 只调用 GPT 公开接口，不再遍历 GPT 内部 Block/Attention。
5. Step03 Functional Verification Workflow 支持显式指定 Dataset、Tokenizer 和期望 Tokenizer SHA256；保留原固定样本计数、词表大小与数据身份检查。
6. 增加 Config、KV Cache、Runtime API 和 SFT Runtime 配置测试。

本次替换包是基于上述 Snapshot 的实施候选。生成候选文件不代表用户本地已应用、测试已通过、Git 已提交或 Stage03 已冻结。MacBook CPU 全量回归及云端 GPU/Checkpoint 兼容性验收均待执行。


## 2026-11-30 — Stage03 MacBook Local Acceptance

- 实施基准：`LLM_From_Scratch_to_Chat_20261129_195154.zip`。
- 基准 Git Commit：`fb7c319fb7088113ff8b5986dff03242d42fecef`。
- Stage03 替换包 SHA256：`b57d70a988fc6f91b6441651b4997aeaa2f59c41152a7f076416cc8b5e8efb2f`。
- 补丁完整性、Check Only、11 个文件替换及 Git Diff Check 全部通过。
- MacBook 环境：Python 3.12.13，PyTorch 2.15.0，pytest 9.2.0。
- Python compileall：PASS。
- Stage03 专项测试：82 collected，80 passed，2 skipped，0 failed，8.24s。
- Phase A/B/C 全量回归：354 collected，352 passed，2 skipped，0 failed，59.69s。
- 相比 Stage02 新增 23 项测试，全部通过。
- 两项跳过均为 CUDA 专项测试。
- 真实语料 Functional Verification：CPU/FP32，11/11 PASS。
- Dataset：`outputs/verification/step02/v20261130`。
- Tokenizer SHA256：`cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e`。
- 验证模型参数量：139584。
- Train Loss：6.923357。
- Validation Loss：6.945240。
- Gradient Norm：0.806937。
- Cache/Full Forward 最大 Logits 绝对误差：3.5762787e-07。
- 保留全部已确认模型架构选项、正式实验配置和历史资产。

### Acceptance Evidence

- `Verification_Evidence/Stage03/phase_abc_full_regression_20261130.log`
  - SHA256：`01fd6a173a12a28c8cfa3743a70de41c1153a63ffeb31da6e8ee0a797e43efd3`
- `Verification_Evidence/Stage03/stage03_targeted_tests_20261130.log`
  - SHA256：`bf3186be7723fee74597c7eb25e72082c3ccd93e63606b0b1f41cd8eda207901`
- `Verification_Evidence/Stage03/workflow01_verify_model_20261130.log`
  - SHA256：`8c86893265fd8ac66dfab0cb2b95682a90153b220cdd03f7c7aacea5a93e0ccb`

### Acceptance Status

`STAGE03_LOCAL_PASS_GPU_PENDING`

MacBook 本地技术验收通过。云端 CUDA、正式历史
Base/SFT Checkpoint 兼容性及 GPU 技术验收仍待完成。
本次验收不构成新的正式训练或部署授权。
历史验收记录继续保留。
