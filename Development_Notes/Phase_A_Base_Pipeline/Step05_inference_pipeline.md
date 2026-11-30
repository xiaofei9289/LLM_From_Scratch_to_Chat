# Step05 — Inference Pipeline

## 2026-11-30 — Stage05 Minimal Refactor A–G

**状态：`STAGE05_LOCAL_PASS_GPU_PENDING`**

### 1. 实施基准

- Snapshot: LLM_From_Scratch_to_Chat_20261130_140659.zip
- Commit: 6332fbd068f8c703fd2e4896d04b92e75a0449ee
- Tree: 3714a2f634a0e42f48e10960425b29dee865d7d6
- Patch: Stage05_Minimal_Refactor_20261130.zip
- MacBook 为唯一源码维护端。
- 本次记录编制时，Git Commit 和新 Snapshot 尚待完成。

### 2. 设计原则

- Minimal Refactor + Correctness Hardening。
- 保留六文件 Inference Engine 架构。
- 保留唯一自回归 Generation Loop。
- 保留自研 Prefill、Decode、Static KV Cache。
- 保留 Single Prefill、Cache Replication、Batch Generation。
- 保留 Python codecs UTF-8 增量解码。
- 不引入 Transformers Generation、vLLM 或新依赖。
- Step01 仅允许增加 tiktoken 原生 decode_batch 薄封装。

### 3. A–G 实施内容

| 项目 | 实施内容 |
|---|---|
| A | Sampling 数值正确性、索引及参数校验 |
| B | Generation、Prefill、Decode 输入保护 |
| C | Checkpoint Tokenizer Identity 和 Weight Tying 校验 |
| D | 单样本与批量文本生成逻辑复用 |
| E | 五个真实推理 Workflow 路径及身份适配 |
| F | 回归测试、跨版本验证及验收证据 |
| G | tiktoken 原生 Batch Decode |

### 4. 修改范围

- 生产源码：4 个文件。
- 测试源码：2 个文件。
- Verification Workflow：5 个文件。
- 共修改 11 个文件，新增 317 行、删除 89 行。
- 生产源码净增加 51 行，其中 Step01 增加 4 行。
- Step05 从 665 行增加至 712 行。
- 新增 41 个测试用例。
- 新增模块、删除模块、新增依赖均为 0。
- Tokenizer 词表、BPE 算法、序列化及指纹保持不变。
- Checkpoint Schema 和正式实验配置保持不变。

### 5. MacBook 本地验收

| 验收内容 | 结果 |
|---|---|
| Tokenizer / Inference 专项 | 93/93 PASS |
| Phase A/B/C | 472 passed, 2 CUDA skipped |
| Phase D/E | 74 passed |
| Phase F | 26 passed |
| 全阶段回归 | 574 collected, 572 passed, 0 failed, 2 skipped |
| 容器 Token 跨版本比较 | 40/40 EXACT PASS |
| MacBook 跨版本推理 | 113/113 EXACT PASS |
| 真实 Checkpoint 身份 | 4/4 PASS |
| Workflow01 Loading | 19/19 PASS |
| Workflow02 Generation / Cache | 15/15 PASS |
| Workflow03 Streaming | 13/13 PASS |
| Workflow04 Batch Generation / Decode | 19/19 PASS |
| Workflow05 Quality Evaluation | 10/10 PASS |
| 真实 Workflow 合计 | 76/76 PASS |

### 6. 真实模型复验

- PyTorch 2.15.0，CPU，FP32。
- Model Parameters: 139584。
- Vocabulary Size: 1024。
- Context Length: 128。
- Checkpoint: step 50 / 100 / 150 / 200。
- 复用 outputs/verification/step04/v20261130140118。
- 复用 outputs/verification/step02/v20261130。
- 评估版本: v20261130153415。

| Step | Validation Loss | PPL |
|---:|---:|---:|
| 50 | 5.597824 | 269.838638 |
| 100 | 5.065862 | 158.517015 |
| 150 | 4.870821 | 130.428010 |
| 200 | 4.797224 | 121.173536 |

- 96 组生成结果完整，验证指标与训练历史一致。
- Cache / Full Forward 的最大 Logits 绝对误差为 2.3841858e-06。
- 原生 Batch Decode 与逐行解码文本完全一致。
- Streaming、提前关闭、独立 EOS 和窗口溢出均通过。
- 原始 Tokenizer、Dataset、Checkpoint 和训练历史未改变。

### 7. CPU 性能诊断

- No Cache: 2216.91 tokens/s。
- KV Cache: 4130.88 tokens/s。
- KV Cache 端到端加速: 1.863x。
- Batch Size=8, Batch / Cache: 25031.68 aggregate tokens/s。
- 相对 Serial / Cache 加速: 5.996x。
- 以上仅为本地小模型推理诊断，不代表 GPU 正式模型性能。
- tiktoken 原生 Batch Decode 独立性能收益尚未测量。

### 8. 源码与证据保护

- 最终源码身份: 11/11 PASS。
- 历史冻结资产: 14/14 PASS。
- Stage04 历史证据: 16/16 PASS。
- Post-Freeze 历史证据: 9/9 PASS。
- Stage05 验收日志: 10/10 PASS。
- 新评估报告: 4/4 PASS。
- 意外源码修改: 0。
- 证据目录: Verification_Evidence/Stage05/。
- Stage05 不再主动修改生产源码。

### 9. 后续边界

- CUDA/NCCL 验收仍待云端完成。
- EXP001 历史正式权重兼容性仍待独立验证。
- EXP001 历史正式成果保持冻结。
- EXP002 / EXP003 尚未授权启动正式训练。
- Stage05 完成本地冻结后进入 Stage06 独立设计审查。

---


> **2026-11-28 实施候选更新：** 底层 stream_batch_token_ids 与 stream_token_ids 新增可选 cancel_check/on_sample；默认采样、KV Cache、生成循环不变。 [实现与验收](../Phase_F_Deployment/F01_F04_implementation_and_verification.md)。


> 路径维护说明（Phase 目录重组后）：当前复验命令和源码链接已按新目录更新；原验收日期、结果、冻结版本信息及明确标注的历史命令保持不变。本次路径维护不代表重新执行验收。

> 验收日期：2026-11-25。核心源码基线：`LLM_From_Scratch_to_Chat_20261125_142809.zip`；上游 Step04 包含 CUDA RNG 初始化顺序修复。依据：用户 Windows 环境实际运行日志、37 项自动化测试、5 个专项 Workflow 及 Step04 已验收产物。Git Commit ID：`4491404`。以下实现顺序按模块依赖整理，不代表真实 Git 提交顺序。生成质量部分依据终端日志，尚未独立读取本次生成的四个报告文件。

## 1. 阶段目标与职责边界

Step04 已经得到可恢复的 Base Model Checkpoint。Step05 将模型与 Tokenizer 组织成可复用的自回归推理流水线，实现文本续写、流式输出以及同一 Prompt 的多候选批量生成。

- 输入：Tokenizer、Checkpoint、Prompt、Inference Config。
- 输出：新生成 Token IDs、完整 Token 序列、文本续写、增量文本片段或多个候选结果。
- 正常推理不需要 Dataset、Optimizer、Training Config、训练 RNG 恢复；生成质量评估 Workflow 为复评 Loss/PPL 例外地使用验证集。
- 不进行 Backward、Optimizer Step 或模型参数更新。
- 当前为 Base Model 的文本续写，不等于已完成 SFT、对话模板训练、多轮对话、服务部署或多用户并发请求。

## 2. 整体设计与文件组织

```mermaid
flowchart TD
    A[Step01 Tokenizer] --> L[Loader]
    B[Step04 Checkpoint] --> L
    C[Inference Config] --> L
    L --> M[校验身份、恢复 GPT、加载权重、eval]
    M --> E[Inference Engine: 加载一次]
    P[Prompt 文本] --> E
    E --> T[编码 Prompt / BOS / 特殊 Token 策略]
    T --> F[Single Prefill: 最后位置 Logits]
    F --> S[Sampling: Greedy / Temperature / Top-K]
    S --> N[新 Token / EOS 判断]
    N --> O[有效 Token 增量输出]
    N --> Q{还需继续生成?}
    Q -->|是| W{Cache 可用且窗口未溢出?}
    W -->|是| R[首次 Batch Decode 前复制 Cache]
    R --> D[单 Token / Batch Decode]
    W -->|否| H[最近 context_length Tokens 完整 Forward]
    D --> S
    H --> S
    Q -->|否| X[结束并刷新文本解码器]
    O --> G[统一 Token 流]
    G --> J[收集并解码: generate]
    G --> K[UTF-8 增量解码: stream]
    G --> U[按行收集并解码: generate_batch]
```

| 模块 | 职责 |
|---|---|
| `inference00_config.py` | InferenceConfig；旧版 Checkpoint 模型配置回退 |
| `inference01_loader.py` | 加载 Tokenizer、Checkpoint、模型结构与权重、设备及 eval 模式 |
| `inference02_sampling.py` | Greedy / Temperature / Top-K；单行及批量采样 |
| `inference03_generator.py` | Prefill / Decode、统一生成循环、Cache 管理、文本与 Token 流 |
| `inference04_engine.py` | 一次加载、多次生成；统一参数解析 |
| `inference05_run.py` | 从项目根目录启动推理，打印流式文本 |

KVCache 的存储实现位于 Step03 `model01_components/component06_kv_cache.py`；Step05 决定何时建立、复制、使用及丢弃 Cache。模型计算与推理调度保持分离。

## 3. 核心设计逻辑

### 3.1 Loader：从训练产物恢复模型

1. 加载 `ByteLevelBPETokenizer`。
2. 使用 `torch.load(..., map_location="cpu", weights_only=True)` 读取 Checkpoint。
3. 优先读取保存的 `model_config` 构建 `BaseModelConfig`；旧 Checkpoint 缺失该字段时使用兼容配置。
4. 核对模型词表大小和 Tokenizer 词表大小；有 `tokenizer_sha256` 时校验指纹，不匹配则拒绝。
5. 实例化 GPT，严格加载 `checkpoint["model"]`，移动到所选设备并切换 `eval()`。
6. 返回 `(model, tokenizer, checkpoint_step)`。

旧 Checkpoint 缺少指纹时不能证明词表语义一致，属于兼容路径的明确限制。推理不恢复优化器或训练随机状态，但完整 Checkpoint 文件本身仍被读取；并非推理专用权重格式。

### 3.2 Prompt Encoding 与 Sampling

Prompt 编码遵循训练时的 BOS 规则。默认禁止生成所有特殊 Token；若显式启用 EOS 停止，则放行 EOS，其他特殊 Token 继续禁止。如果词表没有 `<|eos|>`，要求 EOS 停止的文本接口会报错。当前验收词表没有该 EOS，正常生成按 max_new_tokens 结束；受控 Batch 停止测试另选 assistant_end ID 1019，仅用于验证机制。

Model Forward 输出 `[B,T,V]`；生成只需要最后位置 `logits[:, -1, :]`，即 `[B,V]`。Sampling 复制分数而不原地修改原始 Logits，屏蔽禁止 Token，然后：

- Greedy：选择最大分数对应的 Token。
- Temperature：调整分数相对差异，通过 Softmax 形成概率分布。
- Top-K：仅从分数最高的 K 个候选中按概率抽样，K 大于词表大小时截断。
- 单行接口保留原采样路径；多行独立抽样。每个非 Greedy 生成任务拥有独立 `torch.Generator`，固定 Seed 便于同设备复现，不污染全局 RNG。不同设备或不同 Batch 组织方式不要求随机采样逐条完全一致。

### 3.3 Prefill / Decode 与统一生成循环

Prefill 对当前 Prompt 执行一次 Forward，取最后位置 Logits。如启用 Cache，则各层同时写入历史 Key / Value。首个新 Token 直接从该 Logits 采样，不必先执行一次 Decode。之后将上一步生成的 Token 作为下一次输入，得到下一轮 Logits。

`stream_batch_token_ids()` 是唯一的核心循环。`stream_token_ids()` 复用 B=1 路径；`generate_token_ids()` 和 `generate_batch_token_ids()` 收集对应的流式输出，避免维护多套不同的生成逻辑。`max_new_tokens=0` 时不执行 Forward；最后一个生成 Token 后不做多余的下一次 Forward。生成过程中不修改调用者的 Prompt 列表。

### 3.4 Static KV Cache 与上下文窗口

Cache 每层分别存储 K/V，按 Context Length 预分配容量。Step05 只在初始 Prompt 长度不超过容量且启用 Cache 时创建它。后续 Decode 输入长度为 1，复用历史 K/V；注意力仍然需要读取历史 K/V，不是所有计算都变成常数。

当前采取「窗口溢出后回退无 Cache」方案：

- Prompt 长度小于等于容量：可正常 Prefill、Decode。
- 追加 Token 使上下文超过容量：丢弃旧 Cache，此后使用最近 context_length 个 Token 完整 Forward。
- 初始 Prompt 已超过容量：直接截取最近窗口，不创建 Cache。

该方案保留无 Cache 的截断及位置重计算语义，结构简单。不是 Sliding Window Cache、环形 Cache 或 Paged Attention，溢出后不重新建立 Cache。

### 3.5 Streaming 与 UTF-8 增量解码

普通生成先收集 Token，再统一解码；Streaming 逐步消费 Token 流，使用 `codecs` UTF-8 incremental decoder 缓冲跨 Token 的字节，完整字符才输出。正常结束时 `final=True` 刷新残留字节，源码指定 `errors="replace"`。提前关闭文本流通过 `closing()` 向底层 Token 流传播，停止后续 Forward。

`generate()` 默认包含 Prompt；`stream()` 默认只返回续写。显式使用 `include_prompt` 可统一两者。流式输出一个片段并不一定对应一个 Token；一个字符可能需要多个 Token 才能解码。Streaming 改变交付方式，不应改变同设备同条件的生成内容。

### 3.6 Batch Generation

当前是同一 Prompt 生成 N 个候选，而非不同 Prompt 的混合 Batch。

1. Single Prefill：共同 Prompt 的输入形状为 `[1,T]`。
2. 将首个 Logits 扩展为 N 行，独立采样。
3. 首次需要 Batch Decode 时复制各层有效 Cache 前缀，给每个候选独立存储空间。
4. Batch Decode 输入为 `[N,1]`；无 Cache 时为 `[N,T_window]`。
5. 各行独立 EOS 停止；仅活动行参与 Sampling。已结束行使用内部占位保持固定 Batch 与 Cache 位置同步，不将占位及停止 Token 对外返回。
6. 所有行结束或达到最大生成长度时停止。

固定 Batch 不会在每次 EOS 时动态压缩 Forward Batch；不等同于 Continuous Batching、跨请求 Prefix Cache 或并发服务调度。

### 3.7 Inference Engine 与运行入口

`InferenceEngine` 构造时调用 Loader 一次，此后复用模型及 Tokenizer。提供 `generate()`、`stream()`、`generate_batch()`。参数解析区分未指定和显式 None（例如关闭 Top-K 或随机 Seed），保留显式 False、0 等有效值。`inference05_run.py` 通过配置驱动流式输出；实际使用时应将默认配置的 Checkpoint/Tokenizer 路径指向所需真实产物。

## 4. 阶段验收与实际运行

环境：Windows，Python 3.12.13，uv 0.11.32，pytest 9.2.0，PyTorch 2.15.0+cu132，tiktoken 0.14.0，RTX 3060 Ti。所有真实推理计算均为 FP32。

### 4.1 Readiness Verification — 61/61

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment --step 5
```

环境检查 21/21；导入检查 40/40（Step00 4、Step01 5、Step02 8、Step03 9、Step04 8、Step05 6）。

### 4.2 / 4.3 Automated Tests — 37/37

```powershell
uv run --no-sync python -m pytest Test/test_phase_A/test_step05_inference.py -v
```

实际：37 passed in 2.46s，无跳过。基础 5 项，扩展 32 项。

| 测试组 | 数量 |
|---|---:|
| 原有 Sampling、Generation（3 个 Prompt 长度）、Seed/EOS | 5 |
| Sampling 参数及数学参考 | 7 |
| Generation 参数及零生成 | 4 |
| Prefill / Decode Logits | 1 |
| Single Prefill 与窗口回退 | 4 |
| Batch 独立 EOS | 2 |
| Seed 复现与全局 RNG 隔离 | 1 |
| 提前关闭与模型复用 | 1 |
| Loader 正常、错误与旧版路径 | 5 |
| Prompt 特殊 Token 与缺失 EOS | 2 |
| UTF-8 与关闭传播 | 3 |
| Engine 接口复用及显式参数覆盖 | 2 |
| 合计 | 37 |

### 4.4 Real Checkpoint Loading — 35/35

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow01_verify_loading
```

实际耗时 0.50s。公共检查 3 项，CPU 16 项，CUDA 16 项。四个训练 Checkpoint 全部通过配置、Tokenizer 身份、eval、FP32、设备、参数量、Weight Tying、权重精确一致性与有限值检查。真实 Prompt 编解码和 Forward 均成功；未修改原始产物。

Prompt：`Once upon a time`；编码后 `[1015,79,110,361,699,262,258,630]`（含 BOS）；Logits `[1,8,1024]`；参数量 139,584。

| Checkpoint | CPU Logits 范围 | CUDA Logits 范围 |
|---|---|---|
| 50 | [-4.614845, 5.423719] | [-4.614844, 5.423720] |
| 100 | [-5.403334, 5.207924] | [-5.403335, 5.207924] |
| 150 | [-6.581985, 5.593167] | [-6.581985, 5.593169] |
| 200 | [-6.835893, 6.059459] | [-6.835895, 6.059459] |

Logits 范围变化不能单独证明生成质量改善。CPU/CUDA 浮点值不要求完全相等。

### 4.5 Generation / KV Cache — 26/26

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow02_verify_generation
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow02_verify_generation --repeats 20
```

实际两次均 26/26，耗时 1.84s / 4.49s。公共检查 2 项，每设备 12 项。Step 200、Greedy、有无 Cache 的 Token IDs 完全一致；逐步 Logits 有限且满足 FP32 容差；Seeded Top-K 复现、Engine 文本解码、原产物不变通过。

| 场景 | Prompt / 新 Token 数 | 实际 Cache Forward 路径 (length, cache) | CPU 最大误差 | CUDA 最大误差 |
|---|---|---|---:|---:|
| Short | 8 / 16 | (8,T) + 15×(1,T) | 1.9073486e-6 | 1.6689301e-6 |
| Overflow | 126 / 6 | (126,T), 2×(1,T), 3×(128,F) | 2.3841858e-6 | 1.4305115e-6 |
| Long | 136 / 6 | 6×(128,F) | 0 | 0 |

性能诊断（Prompt 64、新生成 32、预热 2、重复 20）：

| 设备 / 模式 | TTFT ms | 后续 ms/token | 总 ms | Tokens/s |
|---|---:|---:|---:|---:|
| CPU No Cache | 1.174 | 1.164 | 37.263 | 858.76 |
| CPU Cache | 1.231 | 0.670 | 22.056 | 1450.88 |
| CUDA No Cache | 1.817 | 1.680 | 53.895 | 593.75 |
| CUDA Cache | 1.922 | 1.722 | 55.403 | 577.58 |

CPU 加速比 1.689×（5 次：1.873×），CUDA 0.973×（5 次：0.987×）。该小模型下 GPU 没有获得单样本 Cache 加速。可能原因是小模型、短序列、Kernel 启动、同步和管理开销占比较高，尚无 Profiler 分项证据。计时不含模型加载、文本编码/解码，性能仅作诊断。

### 4.6 Streaming — 22/22

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow03_verify_streaming
```

实际耗时 1.23s。公共 2 项，CPU/CUDA 各 10 项。以下场景的 Token 流与收集式生成相同，文本流与完整文本生成在两种 include_prompt 模式下一致。

| 场景 | Prompt Tokens | 新 Token 数 | Cache |
|---|---:|---:|---|
| Greedy Short | 8 | 16 | True |
| Seeded Top-K Unicode | 17 | 24 | True |
| Long Prompt | 227 | 8 | False |

零生成无需 Forward；首次文本片段 `' ,'` 后关闭流，只执行 1/16 次 Forward；Engine 可继续复用。受控字节序列 `[228,189,160,240,159,153,130,228,189]` 的跨 Token 字符和末尾残缺字节检查通过。终端日志最后一个片段显示为空引号，故不单凭日志断言具体字符显示；源码为 UTF-8 replace 策略，自动化测试覆盖 `A` 加残缺字节的替换字符。CPU/CUDA 的 Seeded Top-K 文本不同不构成失败；比较的是同设备流式与完整生成。受控测试不证明模型会自然生成中文或 Emoji。

### 4.7 Batch Generation — 32/32

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow04_verify_batch
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow04_verify_batch --repeats 20
```

两次均通过，耗时 15.44s / 42.93s。公共 2 项，每设备 15 项。Serial / Batch / Cache / Stream 的 Greedy Token IDs 一致，Logits 有限且满足容差，固定 Seed 复现、全局 RNG 隔离、Engine 接口与零生成均通过。真实随机采样的四个候选均不同（4/4，仅诊断）。

| 场景 | Prompt / Batch / New | 实际 Forward (B,T,cache) | CPU/CUDA 最大误差 |
|---|---|---|---:|
| Short | 8 / 4 / 16 | (1,8,T) + 15×(4,1,T) | 1.9073486e-6 |
| Overflow | 126 / 4 / 6 | (1,126,T), 2×(4,1,T), 3×(4,128,F) | 1.9073486e-6 |
| Long | 136 / 4 / 6 | (1,128,F) + 5×(4,128,F) | 0 |

Independent EOS：测试专用停止 ID 1019（assistant_end），有无 Cache 均通过，活动采样行数 `[3,2,1]`、返回长度 `[0,1,2]`。没有把 EOS 或内部占位返回。固定 Batch 仍可能计算已结束行。

性能诊断（Prompt 64、新生成 32/行、预热 2、重复 20；吞吐量为所有候选合计）：

| Device | B | Serial Cache ms | Batch No Cache ms | Batch Cache ms | Batch Cache tokens/s | 加速比 vs Serial Cache |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 1 | 18.041 | 33.371 | 18.012 | 1776.57 | 1.002× |
| CPU | 2 | 35.958 | 48.517 | 19.929 | 3211.47 | 1.804× |
| CPU | 4 | 72.718 | 79.671 | 20.835 | 6143.46 | 3.490× |
| CPU | 8 | 144.952 | 138.504 | 23.443 | 10920.22 | 6.183× |
| CUDA | 1 | 52.162 | 51.153 | 52.032 | 615.01 | 1.002× |
| CUDA | 2 | 106.483 | 54.371 | 53.894 | 1187.52 | 1.976× |
| CUDA | 4 | 214.861 | 55.452 | 54.818 | 2335.01 | 3.920× |
| CUDA | 8 | 432.845 | 57.248 | 55.909 | 4578.87 | 7.742× |

5 次测量时 B=8 加速比 CPU 6.424×、CUDA 7.806×。两次趋势一致：Batch 并行显著提升总吞吐量；CPU 同时受益于 Cache，CUDA 在当前模型规模下 Cache 的额外收益较小。这里不能据此推广到大型模型，也不代表单个请求的速度或服务 QPS。

### 4.8 Generation Quality Evaluation — 10/10（评估流程验收）

```powershell
uv run --no-sync python -m Workflows.Phase_A_Base_Pipeline.step05_inference.workflow05_evaluate_generation
```

实际使用 CUDA，耗时 12.80s。10 项检查全部通过：Tokenizer 身份、Dataset 发布及文件存在、Dataset 指纹、完整历史、完整验证集、四个模型身份、复评指标一致、生成矩阵及 Token 合法性、报告写出、原始产物未改变。

#### 评估设置

- Step02 v002：146 个验证 Sample，context_length=128，batch_size=4，不丢尾，所有 Checkpoint 使用同一验证集。
- Step04 v002：Step 50 / 100 / 150 / 200，模型参数量 139,584，词表 1,024。
- 六个 Prompt：`Once upon a time`、`The history of the city`、`The earth is`、`He was born in`、`The team won the`、`In the following year`。
- 四组 Sampling：Greedy；Temperature 0.8/Top-K 20/Seed 42；同设置 Seed 43；Temperature 1.0/Top-K 50/Seed 42。
- 每次生成 64 Token，启用 Cache，禁止特殊 Token，不启用 EOS；4×6×4=96 条，合计 6,144 个新 Token 位置。完成矩阵及合法性检查通过。

#### 定量结果

| Global Step | Validation Loss | Perplexity | 来源 |
|---:|---:|---:|---|
| 0 | 6.932615 | 1025.171775 | Step04 历史基准 |
| 50 | 5.597799 | 269.831907 | Step05 复评 |
| 100 | 5.065868 | 158.518023 | Step05 复评 |
| 150 | 4.870831 | 130.429305 | Step05 复评 |
| 200 | 4.797223 | 121.173410 | Step05 复评 |

Loss 较初始下降约 30.80%，PPL 下降约 88.18%。验证集上的 Token 预测能力改善；后期边际改善减缓，但不能单独据此判断训练已饱和或过拟合。

#### 文本生成的定性观察

同一故事 Prompt、`topk20_seed42` 的实际输出节选（省略后半段）：

| Step | 生成文本节选 |
|---:|---|
| 50 | `the the croaeing the in and for ,atpyooolsed ...` |
| 100 | `the the bling , was satuit . The Proroed the bred ...` |
| 150 | `, the line , cavininicicualclined a siericices of the 1814 ...` |
| 200 | `, the licana in anning and NovAAAASAAFSSP Maa , 207 ...` |

Greedy 在多个 Prompt 中产生高频词、数字和字符组合循环；Step 200 仍出现 `the the ...`、长串 `o`/`0` 和 `tatata...`。随机采样产生更多不同词片段及标点，但依然有明显拼写错误、语法缺陷和语义不连贯。早期的 `= = =`、数字及类似 `@-@` 的输出也与 WikiText 的文本格式特征相符，但不能仅凭生成内容确认数据清理缺陷。

结论：模型逐渐学习局部统计规律，但远未具备稳定连贯的语言生成能力。Loss/PPL 的改善不保证每个生成样本的质量单调提高。Sampling 影响输出分布，不能替代训练；最后一组同时改变 Temperature 和 Top-K，不能单独归因。当前模型仅经过约 20.48 万训练 Token 位置、200 次更新，规模、数据量和训练计划均为功能验收而非语言质量目标。

#### 生成报告与分析边界

输出路径：`outputs/verification/step05/generation_quality/v001/`。

- `validation.csv`：Validation Loss/PPL；
- `generation.csv`：逐条生成文本、Token IDs、参数及 Token 指标；
- `generation_summary.csv`：按 Checkpoint 与 Sampling 汇总；
- `generation.txt`：人工横向阅读。

Workflow 记录 Distinct-1（不同 Token 数/总 Token 数）、Distinct-2（不同相邻 Token 对数/总相邻 Token 对数）、Adjacent Repeat（相邻相同 Token 对数/总相邻 Token 对数）。这三项是诊断而非语言质量充分指标。当前仅收到完整终端日志，尚未收到上述四个实际报告文件，无法独立核验 CSV 内容、逐 Token 指标或提供真实分组均值；不虚构指标。运行日志已报告全部文件写出，评估流程验收通过。

## 5. 复验文件与阶段性结论

```text
Test/test_phase_A/test_step05_inference.py
Workflows/Phase_A_Base_Pipeline/environment_validation/workflow01_check_environment.py
Workflows/Phase_A_Base_Pipeline/step05_inference/
    workflow01_verify_loading.py
    workflow02_verify_generation.py
    workflow03_verify_streaming.py
    workflow04_verify_batch.py
    workflow05_evaluate_generation.py
Development_Notes/Phase_A_Base_Pipeline/Step05_inference_pipeline.md
```

| 验收阶段 | 实际结果 |
|---|---:|
| Step05.1 Readiness | 61/61 |
| Step05.2 基础测试 | 5/5 |
| Step05.3 扩展测试 | 32/32 |
| Step05.4 Loader | 35/35 |
| Step05.5 Generation / KV Cache | 26/26 |
| Step05.6 Streaming | 22/22 |
| Step05.7 Batch Generation | 32/32 |
| Step05.8 Quality Evaluation（流程） | 10/10 |
| 合计 | **223/223** |

重复性能测试不重复计数。Step05.9 为本文档整理，不新增数字验收项。

Step00–05 历史分阶段累计为 32 + 50 + 71 + 95 + 124 + 223 = 595 项检查，包含重复的上游导入与环境检查，不是 595 个独立单元测试。六个阶段在各自约定的验收条件下全部通过。未声称已对所有运行条件、边界或未来规模做完验证。

### 5.1 当前实现的限制与后续工作

- 首先冻结已验收核心实现，保存 Git 提交号及真实配置、产物版本；在最终仓库上执行整体回归（包括已有 `Test/test_phase_A/test_end_to_end.py`），确认最终文件组合，而非仅累计阶段结果。
- 若目标是改善 Base Model 质量，使用更充足且干净的语料、更合理的模型规模与训练预算，保持固定验证集与统一生成评估。单独建立新训练实验；不要将 200 步验收任务直接当成质量达标的正式模型，也不要随意改变严格 Resume Training 的原调度配置。
- 若目标是从 Base Model 走向 Chat，后续需要明确对话模板、特殊 Token、SFT 数据格式、回答区域 Loss Mask、对话能力评估等。当前的特殊 Token 存在不等于训练过对话能力。
- 若目标是部署及性能优化，后续再验证更大模型、长上下文、混合精度、显存占用、Profiler、不同 Prompt 批处理、服务并发、Cache 管理和端到端用户延迟。现阶段不为极小模型的性能结果引入不必要的复杂实现。

**阶段结论：Step05 推理功能与评估流程已验收；当前 Base Model 质量仍较弱，后续质量训练和 Chat 能力不属于此次通过的范围。** 归档 Commit：`4491404`。
