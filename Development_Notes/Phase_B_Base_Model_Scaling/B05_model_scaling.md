# B05 — Model Scaling（模型规模与配置落实）

> 日期：2026-11-25  
> 源码基准：`LLM_From_Scratch_to_Chat_20261125_212631(2).zip`；保留历史记录与 YAML 方案，新增 EXP003。  
> 状态：本地候选配置已实现；此前结构验收通过，本次 Test 目录迁移后待锁定环境复验；正式 Tokenizer、语料、上下文长度和训练资源待云端确认。  
> 本次新增 EXP003 候选模型、不修改 Step00–05，不训练完整模型。

## 1. 目标与阶段关系

B00 冻结三组实验的目标规模，B04 确定目标词表。B05 将架构参数落实到独立的 YAML 实验配置，复用既有 `BaseModelConfig` 和 `GPT`，通过低资源测试验证结构、参数量及配置接口。它不是 Scaling Laws 实验，也不是再次寻找合适的模型规模。

```mermaid
flowchart TD
    A[B00: 三组实验目标] --> C[B05: 独立模型配置]
    B[B04: Tokenizer 目标词表] --> C
    C --> D[复用 BaseModelConfig]
    D --> E[Meta Device 实例化 GPT]
    E --> F[验证参数量、权重共享和输出形状]
    F --> G[B06: Training Configuration]
    G --> H[B07-A: 本地小规模验证]
    H --> I[云端正式 Tokenizer 与 Dataset]
    I --> J[核验实际词表和 Context Length]
    J --> K[B07-B: 正式规模 Pilot]
    K --> L[B08: 正式预训练]
```

## 2. 三组候选模型配置

| 配置字段 | EXP001 — MyModel-MiniMind | EXP002 — MyModel-Nanochat | EXP003 — Classic d20 |
|---|---:|---:|---:|
| 对照对象 | MiniMind2 Dense 104M | sh-lee/nanochat-d12-base 185.60M | 经典 Nanochat d20（560,988,160） |
| vocab_size | 6400 | 65536 | 65536 |
| context_length（候选） | 512 | 2048 | 2048 |
| d_model | 768 | 768 | 1280 |
| n_layers | 16 | 12 | 20 |
| n_heads | 8 | 6 | 10 |
| n_kv_heads | 2 | 3 | 2 |
| head_dim（派生） | 96 | 128 | 128 |
| n_rep（派生） | 4 | 2 | 5 |
| mlp_type | swiglu | swiglu | swiglu |
| d_ff | 2048 | 4096 | 5184 |
| qk_norm_scale | 1.0 | 1.0 | 1.0 |
| norm_eps | 1e-5 | 1e-5 | 1e-5 |
| rope_theta | 10000.0 | 10000.0 | 10000.0 |
| tie_weights | True | True | True |
| use_residual_scaling | False | False | False |
| use_embedding_residual | False | False | False |
| 预期可训练参数量 | 104,030,976 | 184,830,720 | 560,712,960 |

EXP001 对齐 MiniMind2 主要架构维度。EXP002 采用近似总参数预算的 System-level Benchmark：保留 GQA、SwiGLU、Weight Tying，使用 FFN 4096 匹配参考总参数量；不宣称 MLP 参数量、训练 FLOPs 或架构完全相同。三组独立初始化，后续使用各自的 Tokenizer、Dataset 和 Checkpoint。

Context Length 不增加当前 RoPE 模型的可训练参数量；它影响 RoPE buffer、训练样本长度、激活与 Attention/Logits 成本。512、2048 暂为候选值，变更后必须重建对应的 Dataset 索引并复验，不能使用旧索引或不兼容 Checkpoint。

EXP003 采用 20 层、1280 hidden size、10 Q / 2 KV heads、FFN=5184，保持自研 GQA + SwiGLU + Weight Tying；比经典参考 560,988,160 少 275,200（约 0.049%）。选择 KV=2 是为了支持 TP=2 整头划分，且保持 GQA；并不复刻原参考注意力结构。PP=2 可等层划分，但首尾权重共享必须单独适配，不能仅凭拓扑通过就视为可训练。d32 不再纳入候选配置。

## 3. 参数量推导与实际统计

记 V 为词表大小，D 为隐藏维度，L 为层数，F 为 FFN 宽度，r = n_kv_heads / n_heads。对于当前无 bias、共享 Embedding/LM Head、SwiGLU、无可选残差参数、QK Norm 无 affine 的 GPT：

- Embedding / LM Head：V × D（共享权重只计一次）。
- Attention：L × (2D² + 2rD²)，对应 Q、O 与 K、V 投影。
- MLP：L × 3DF，Gate / Up / Down 三个矩阵。
- RMSNorm：(2L + 1) × D；每层两个 affine RMSNorm，加一个最终 RMSNorm。
- RoPE cos/sin 是非训练 buffer，不计入可训练参数。

| 组成 | EXP001 | EXP002 | EXP003 — Classic d20 |
|---|---:|---:|---:|
| Embedding / LM Head | 4,915,200 | 50,331,648 | 83,886,080 |
| Attention | 23,592,960 | 21,233,664 | 78,643,200 |
| MLP | 75,497,472 | 113,246,208 | 398,131,200 |
| RMSNorm | 25,344 | 19,200 | 52,480 |
| 总计 | 104,030,976 | 184,830,720 | 560,712,960 |

实际验收调用 `sum(p.numel() for p in model.parameters() if p.requires_grad)`，而不是累加 state_dict 中可能重复出现的共享权重。EXP002 比发布者记录的 185,597,952 参数少 767,232（约 0.41%）。

## 4. 文件组织与接口

本阶段正式采用用户实现的 YAML 配置方案，复用原有 Loader，前两份 YAML 保持不变，新增 EXP003 YAML。本次同步实验配置测试及开发文档；不修改 GPT、Optimizer 或 Trainer。

```text
Experiment_Settings/
├── config_loader/
│   └── config_loader.py
└── pretraining_configures/
    ├── exp001_minimind_104m.yaml
    ├── exp002_nanochat_185m.yaml
    └── exp003_nanochat_d20_561m.yaml
Test/
├── test_phase_A/
└── test_phase_B/
    └── test_phaseb01_model_configs.py
Development_Notes/
└── Phase_B_Base_Model_Scaling/
    └── B05_model_scaling.md
pyproject.toml
uv.lock  # 在本地通过 uv lock 更新
```

`load_experiment(path)` 使用 `yaml.safe_load()` 读取实验配置，并检查顶层是字典；`build_model_config(settings)` 将 `settings["model"]` 直接传递给 `BaseModelConfig`。每次构建返回独立对象。YAML 显式填写架构参数，不增加 Registry 或额外配置类。B06 可在现有 YAML 中新增 training 节，并在 Loader 中复用 TrainingConfig。尚未确定的训练参数不在本阶段预填。

```python
from Experiment_Settings.config_loader.config_loader import (
    load_experiment, build_model_config,
)
from Step03_model.model03_GPT_model.gpt_model import GPT
import torch

settings = load_experiment(
    "Experiment_Settings/pretraining_configures/exp001_minimind_104m.yaml"
)
config = build_model_config(settings)
with torch.device("meta"):
    model = GPT(config)
print(config)
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

在 pyproject.toml 中声明 `pyyaml>=6.0.4`（与 211951 已有 uv.lock 的约束一致；历史测试使用 6.0.3），将 `Experiment_Settings*` 加入 setuptools namespace 包发现，并声明 `Experiment_Settings.pretraining_configures` 的 `*.yaml` 为 package data。其余依赖版本和 CUDA 13.2 索引保持不变。当前仍建议从 Git Clone 的项目根目录执行；本轮未构建或验证 wheel 安装。

211951 中已有 uv.lock（PyYAML 锁定 6.0.4）；本次保留原锁文件，声明约束同步后先检查锁。替换文件后，在本地项目根目录执行：

```powershell
uv lock --check
uv sync --locked --inexact
```

若 `uv lock --check` 失败，先执行 `uv lock` 再检查。`uv sync --locked --inexact` 保留环境中已有的额外工具（如 pytest）。若环境没有 pytest，可使用 `uv run --with pytest python -m pytest ...` 运行测试。不要在锁文件更新前使用 `--no-sync` 期待自动安装 PyYAML。当前 211951 归档已无旧 Python 配置文件，无需删除任何文件。

## 5. 本地验证及证据

本轮三组候选配置与并行拓扑专项合计 13 passed（PyTorch 2.10 CPU）；扩展 Step02/03 回归合计 55 passed、3 errors（缺 tiktoken）、2 warnings。详见根目录 B06_parallel_foundation_README.md。历史验证记录如下保留。

当前 `Test/test_phase_B/test_phaseb01_model_configs.py`，通过实际 YAML 与 Loader 对三组候选配置分别检查：

- 实验名称、架构字段、目标词表、上下文长度、可选优化开关。
- 每次构建返回独立配置对象，`BaseModelConfig(**asdict(config))` 可恢复配置。
- 使用 Meta Device 实例化完整层数；检查 Embedding 与 LM Head 是同一个权重对象。
- 完整候选 Context Length 的符号前向输出形状分别为 `(1, 512, 6400)`、`(1, 2048, 65536)`、`(1, 2048, 65536)`。
- 可训练参数量分别为 104,030,976、184,830,720 和 560,712,960。

另有一项负例检查：顶层不是 mapping 的 YAML 应被 Loader 拒绝。

历史记录（以下保留当时的原命令和测试数字）：在解包的 204148 源码副本中加入用户 YAML 方案及当时的专项测试后，以 PyTorch 2.10.0+cpu、PyYAML 6.0.3 实际执行：

```bash
python -m pytest Test/test_phase_b_model_configs.py Test/test_step03_model.py -q
```

结果：33 passed（YAML 配置测试 2 项、Loader 负例测试 1 项、原 Step03 测试 30 项；2.48 秒；运行时设置 OMP_NUM_THREADS=2、MKL_NUM_THREADS=2）。原 Step03 测试覆盖小模型真实 Forward/Backward、GQA/MHA/MQA、RoPE、KV Cache 等既有功能。新配置测试不分配完整权重、不产生真实 Logits 数值，不证明正式规模训练或 GPU 显存可行，也不等于完整项目回归已执行。

211951 的测试目录已迁移；本次将 B05 专项测试与 Phase A Tokenizer 独立性测试的 `parents[1]` 改为 `parents[2]`。

本次修复验证（211951 临时副本，Python 3.13.5、PyTorch 2.10.0+cpu、PyYAML 6.0.3）：B05 专项及 Step03/04/05 合计 91 passed、12 skipped（3.52 秒）。两处父目录目标均已核对存在；Step01 的隔离进程测试尚未执行（缺 tiktoken），完整回归受 pyarrow/tiktoken 缺失限制。`uv lock --check --offline` 因缺 Python 3.12 未能完成；仅静态核对依赖声明与现有锁元数据一致。

用户本地建议复验（项目根目录，已恢复 uv 环境）：

```powershell
uv run --no-sync python -m pytest Test/test_phase_B/test_phaseb01_model_configs.py -v
uv run --no-sync python -m pytest Test/test_phase_A/test_step03_model.py -v
```

本次未在项目锁定的 PyTorch 2.15.0 / CUDA 13.2 环境执行。完成依赖锁更新并在本地锁定依赖环境中再次通过后，记录实际日志。无需下载正式语料或分配真实规模 GPU 权重。

## 6. 云端最终配置核验

B05 设计与候选配置已完成，当前锁定环境复验待执行；不冻结尚未产生的 Tokenizer 身份。云端执行 B03/B04 后：

1. 检查实际词表精确为 6400 / 65536，记录 Tokenizer 指纹；若不满足，返回 B04 调整训练样本，不用无意义 Token 凑数或静默改词表大小。
2. 使用最终 Context Length 准备相同版本的 Train/Val Dataset，并确认 Sample Index 与配置匹配。
3. 核对训练入口已有的 Tokenizer 大小及指纹检查；正式训练不使用 tokenizer_path=None 的合成测试分支。
4. 用实际配置统计参数量并保留记录；B07-B 实测显存、吞吐、Loss、保存/恢复，确认正式训练可行。
5. 保留各组独立的配置、语料身份、Tokenizer、Checkpoint 和运行版本。配置变动需要记录并重新验证，不覆盖 Phase A 冻结基线。

## 7. 下一步

B06 — Training Configuration：基于已落实的候选模型，设计 TrainingConfig、FP32 对照、BF16 AMP 与四卡 Native DDP 方案（高级并行暂缓，保留拓扑扩展基础）、Micro Batch、Gradient Accumulation、Learning Rate、Warmup、有效 Token 预算、Checkpoint 和 Validation 间隔。实际训练 Steps 依赖云端编码结果；本地优先完成可复用配置与小规模验证。B05 不预先指定最终训练超参数，也不启动正式训练。
