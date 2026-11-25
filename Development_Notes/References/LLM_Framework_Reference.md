# LLM Framework Reference — 开源框架与自研项目对照笔记

> 对应项目：LLM_From_Scratch_to_Chat  
> 整理日期：2026-11-25  
> 用途：根据实际开发任务快速查找成熟框架、官方文档、关键 API 和源码入口；在理解自研实现之后学习如何使用工业级工具。

## 1. 快速索引：遇到什么问题，找什么框架？

| 任务 | 优先查找 | 进一步研究 |
|---|---|---|
| 下载、读取、划分语料 | Hugging Face Datasets | DataTrove |
| 大规模语料清洗、去重 | DataTrove | Datasets、PyArrow |
| BPE 训练、编码、解码 | Hugging Face Tokenizers | SentencePiece、tiktoken |
| Dataset、DataLoader、Sampler | PyTorch | Megatron Core |
| Memmap、Document/Sample/Shuffle Index | Megatron Core | NumPy memmap |
| GPT、RoPE、GQA、SwiGLU、RMSNorm | Hugging Face Transformers | Megatron Core、PyTorch |
| Training Loop、Scheduler、Checkpoint | Transformers Trainer | Accelerate、PyTorch |
| 混合精度、多 GPU 训练 | Accelerate、PyTorch | DeepSpeed、Megatron Core |
| 大模型显存优化、参数分片 | DeepSpeed ZeRO、PyTorch FSDP | Megatron Core |
| Sampling、KV Cache、文本生成 | Transformers `generate()` | vLLM、SGLang |
| Streaming、多请求并发、推理调度 | vLLM | SGLang |
| YAML 配置及实验参数管理 | PyYAML、Hydra | OmegaConf |
| SFT、DPO、GRPO | TRL | LLaMA-Factory、Axolotl |
| LoRA、QLoRA | PEFT | bitsandbytes（量化后端之一） |
| Chat Template、多轮上下文 | Transformers | vLLM、SGLang（服务层） |
| Benchmark、模型能力评估 | lm-evaluation-harness | OpenCompass、参考项目评估代码 |
| GPU 模型部署 | vLLM、SGLang | TensorRT-LLM |
| 本地 CPU/GPU 量化推理 | llama.cpp | Transformers |
| 单元测试、回归测试 | pytest | PyTorch 测试工具 |
| GPU Kernel、性能优化 | PyTorch Profiler、Triton | CUDA |

## 2. 当前项目 Step00–05 的对应关系

### Step00 — Corpus（语料处理）

自研功能：语料来源配置、下载、文档读取、Train/Validation 划分。

| 工具 | 适合做什么 | 官方入口 | 关键词 / API |
|---|---|---|---|
| Hugging Face Datasets | 加载本地或 Hub 数据、转换、划分、流式读取 | [文档](https://huggingface.co/docs/datasets/index) · [源码](https://github.com/huggingface/datasets) | `load_dataset`, `map`, `filter`, `train_test_split`, `streaming=True` |
| DataTrove | 大规模文本预处理、过滤、去重、数据流水线 | [源码与指南](https://github.com/huggingface/datatrove) | pipeline, readers, filters, MinHash deduplication, writers |
| PyArrow | Parquet、Arrow 表格及列式读取 | [文档](https://arrow.apache.org/docs/python/) | `ParquetFile`, `iter_batches`, Arrow Table |

**学习重点：** 从原始文档到可迭代语料的过程；切分与去重如何防止评估泄漏。框架不会自动保证数据质量或验证集无污染。

### Step01 — Tokenizer（分词器）

自研功能：BPE pair 统计、合并规则、词表生成、Encode/Decode。

| 工具 | 适合做什么 | 官方入口 | 关键词 / API |
|---|---|---|---|
| Hugging Face Tokenizers | 高性能 Tokenizer 训练与编码 | [文档](https://huggingface.co/docs/tokenizers/index) · [源码](https://github.com/huggingface/tokenizers) | `Tokenizer`, `BPE`, `BpeTrainer`, `ByteLevel`, `train_from_iterator`, `encode`, `decode` |
| SentencePiece | 从原始文本训练 BPE 或 Unigram | [源码与指南](https://github.com/google/sentencepiece) | `SentencePieceTrainer`, `SentencePieceProcessor`, BPE, Unigram |
| tiktoken | 高效使用 BPE 编码及研究预分词、merge ranks | [源码与指南](https://github.com/openai/tiktoken) | `Encoding`, `encode`, `decode`, `mergeable_ranks` |

优先学习 HF Tokenizers：与自研 BPE 的训练、保存、加载接口最容易建立对应关系。tiktoken 不应简单理解成一个与 HF Tokenizers 等价的完整通用训练框架。

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

tokenizer = Tokenizer(BPE())
tokenizer.pre_tokenizer = ByteLevel()
tokenizer.decoder = ByteLevelDecoder()
trainer = BpeTrainer(vocab_size=6400, initial_alphabet=ByteLevel.alphabet())
tokenizer.train(["corpus.txt"], trainer)
tokenizer.save("tokenizer.json")
```

这只是接口示例；预分词、特殊 Token、合并规则等不同都会导致词表与自研 BPE 不同。

### Step02 — Data Pipeline（数据流水线）

自研功能：Token IDs、二进制文件、Memmap、文档索引、样本索引、Shuffle Index、Dataset、DataLoader、循环 Batch Sampler。

| 工具 | 适合做什么 | 官方入口 | 关键词 / API |
|---|---|---|---|
| PyTorch Data | 通用数据加载、采样、批处理 | [文档](https://docs.pytorch.org/docs/stable/data.html) | `Dataset`, `IterableDataset`, `DataLoader`, `Sampler`, `BatchSampler` |
| NumPy | 大文件内存映射读取 | [memmap 文档](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) | `np.memmap`, dtype, offset |
| HF Datasets | Arrow 数据存储、映射与流式处理 | [文档](https://huggingface.co/docs/datasets/index) | `map`, `IterableDataset`, `save_to_disk`, `load_from_disk` |
| Megatron Core | 大规模预训练的索引式数据加载 | [Dataset API](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/core/datasets.html) · [源码](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core/datasets) | `IndexedDataset`, `GPTDataset`, Document/Sample/Shuffle Index |

**最值得对照源码：Megatron Core。** 它的 `.bin` / `.idx` 数据组织及三类索引与你的实现有直接的概念对应；但样本边界、跨文档策略、shuffle 与续训语义并非必然相同。不要假设 HF Datasets 能直接替换所有自研索引逻辑。

### Step03 — Model Architecture（模型架构）

自研功能：Token Embedding、RMSNorm、RoPE、MHA/GQA/MQA、QK Norm、SwiGLU/ReLU²、Transformer Block、GPT、Weight Tying、KV Cache。

| 工具 | 适合做什么 | 官方入口 | 关键词 / API |
|---|---|---|---|
| PyTorch | 张量计算、Autograd、基础神经网络 | [文档](https://docs.pytorch.org/docs/stable/index.html) | `nn.Module`, `nn.Linear`, `nn.Embedding`, `F.scaled_dot_product_attention` |
| HF Transformers | 使用或初始化现成模型架构 | [文档](https://huggingface.co/docs/transformers/index) · [源码](https://github.com/huggingface/transformers) | `AutoConfig`, `AutoModelForCausalLM`, `LlamaConfig`, `Qwen3Config`, `from_pretrained`, `from_config` |
| Megatron Core | 可并行化 Transformer 组件、大规模训练 | [文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html) | TransformerConfig, TransformerLayer, tensor parallelism |
| FlashAttention | 高效 Attention 算法与 GPU 实现 | [源码与指南](https://github.com/Dao-AILab/flash-attention) | IO-aware attention, causal attention, GQA |

源码阅读入口：[Llama](https://github.com/huggingface/transformers/tree/main/src/transformers/models/llama)、[Qwen3](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3)。重点对比 Attention、MLP、Norm、Rotary Embedding 与模型 Forward。

```python
from transformers import LlamaConfig, LlamaForCausalLM

config = LlamaConfig(
    vocab_size=6400,
    hidden_size=768,
    num_hidden_layers=16,
    num_attention_heads=8,
    num_key_value_heads=2,
    intermediate_size=2048,
    max_position_embeddings=512,
    tie_word_embeddings=True,
)
model = LlamaForCausalLM(config)
```

此示例是从随机初始化开始创建维度相近的框架模型，并不是自研 EXP001 的精确复现。QK Norm、RoPE、初始化及计算顺序等仍可能不同。

### Step04 — Training Pipeline（训练流水线）

自研功能：Cross-Entropy、Muon + AdamW、Scheduler、Gradient Accumulation、Gradient Clipping、Checkpoint、Resume、Evaluator、Trainer。

| 工具 | 适合做什么 | 官方入口 | 关键词 / API |
|---|---|---|---|
| PyTorch | 自定义训练循环、优化器、AMP | [文档](https://docs.pytorch.org/docs/stable/index.html) · [AMP](https://docs.pytorch.org/docs/stable/amp.html) | `backward`, `optimizer.step`, `zero_grad`, `autocast`, `GradScaler` |
| HF Trainer | 封装训练与评估循环 | [Trainer 文档](https://huggingface.co/docs/transformers/main_classes/trainer) | `Trainer`, `TrainingArguments`, `train`, `evaluate`, `resume_from_checkpoint` |
| Accelerate | 保留自定义训练循环，简化多 GPU 与混合精度 | [文档](https://huggingface.co/docs/accelerate/index) · [源码](https://github.com/huggingface/accelerate) | `Accelerator`, `prepare`, `backward`, `accumulate`, `save_state` |
| DeepSpeed | 大模型训练显存优化和分布式训练 | [文档](https://www.deepspeed.ai/) · [源码](https://github.com/deepspeedai/DeepSpeed) | ZeRO-1/2/3, offload, gradient accumulation |
| Megatron-LM / Core | 大规模 LLM 预训练及多维并行 | [源码](https://github.com/NVIDIA/Megatron-LM) · [文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html) | TP, PP, DP, CP, distributed checkpoint |
| PyTorch Distributed | 原生分布式训练与参数分片 | [文档](https://docs.pytorch.org/docs/stable/distributed.html) · [FSDP](https://docs.pytorch.org/docs/stable/fsdp.html) | DDP, FSDP, process group, all-reduce |

选择原则：想直接使用高级训练接口，先看 Trainer；想保留自己的训练循环，先看 Accelerate 和 PyTorch AMP/DDP；遇到大模型显存瓶颈再研究 ZeRO/FSDP；研究大型预训练系统时看 Megatron。

```python
from transformers import Trainer, TrainingArguments

args = TrainingArguments(
    output_dir="outputs",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
    learning_rate=3e-4,
    max_steps=10000,
    bf16=True,
    save_steps=500,
)
trainer = Trainer(model=model, args=args, train_dataset=train_dataset)
trainer.train()
```

示例需要先准备兼容的模型和 Dataset，并确认 BF16 硬件支持。默认 Optimizer、Scheduler、随机状态与数据采样恢复语义并不等价于你现有的 Muon + AdamW 和严格断点续训实现。

### Step05 — Inference Pipeline（推理流水线）

自研功能：Checkpoint Loading、Sampling、Generation Loop、Prefill/Decode、KV Cache、Streaming、同 Prompt 多候选 Batch Generation。

| 工具 | 适合做什么 | 官方入口 | 关键词 / API |
|---|---|---|---|
| Transformers | 本地模型生成、Sampling、Cache、Streamer | [Generation 文档](https://huggingface.co/docs/transformers/main_classes/text_generation) | `generate`, `GenerationConfig`, `TextIteratorStreamer`, `DynamicCache`, `StaticCache` |
| vLLM | 高吞吐推理、多请求调度、API 服务 | [文档](https://docs.vllm.ai/) · [源码](https://github.com/vllm-project/vllm) | `LLM`, `SamplingParams`, PagedAttention, continuous batching, prefix caching |
| SGLang | 高性能推理、结构化生成、缓存复用 | [文档](https://docs.sglang.ai/) · [源码](https://github.com/sgl-project/sglang) | RadixAttention, prefix cache, scheduler, structured output |
| llama.cpp | 本地量化推理、CPU/GPU 混合运行 | [源码与指南](https://github.com/ggml-org/llama.cpp) | GGUF, quantization, `llama-cli`, `llama-server` |
| TensorRT-LLM | NVIDIA GPU 推理优化 | [文档](https://nvidia.github.io/TensorRT-LLM/) · [源码](https://github.com/NVIDIA/TensorRT-LLM) | kernel fusion, quantization, inflight batching |

```python
output = model.generate(
    input_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_k=50,
    do_sample=True,
    use_cache=True,
)
```

**重点区分：** 自研的同 Prompt 多候选 Batch Generation 不等于 vLLM 的多请求 Continuous Batching。后者还需要请求调度、动态加入/退出 batch、KV Cache 分配与回收等机制。

## 3. 横向支撑工具：实验配置、测试与性能分析

| 工具 | 用途 | 官方入口 | 关键词 |
|---|---|---|---|
| PyYAML | YAML 读取与写入 | [文档](https://pyyaml.org/wiki/PyYAMLDocumentation) | `safe_load`, `safe_dump` |
| Hydra | 配置组合、命令行覆盖、实验 sweep | [文档](https://hydra.cc/docs/intro/) | `@hydra.main`, defaults list, multirun |
| OmegaConf | 分层配置、插值、合并、结构化配置 | [文档](https://omegaconf.readthedocs.io/) | `OmegaConf.load`, `merge`, `structured` |
| pytest | 单元测试、集成测试、回归测试 | [文档](https://docs.pytest.org/en/stable/) | fixture, parametrize, raises |
| PyTorch Profiler | 定位算子耗时及显存瓶颈 | [文档](https://docs.pytorch.org/docs/stable/profiler.html) | `torch.profiler.profile`, CPU/CUDA activities |
| TensorBoard | Loss 曲线及训练日志可视化 | [文档](https://www.tensorflow.org/tensorboard) · [PyTorch 接口](https://docs.pytorch.org/docs/stable/tensorboard.html) | `SummaryWriter`, `add_scalar` |
| Weights & Biases | 实验跟踪、参数与指标比较 | [文档](https://docs.wandb.ai/) | `wandb.init`, `wandb.log`, sweep |

当前已选择轻量 YAML + Config Loader，没有必要仅为了框架化引入 Hydra/OmegaConf。只有当实验数量、配置继承或批量搜索的复杂度显著增加时，再考虑迁移。W&B 等服务的使用还需遵守数据上传及隐私要求。

## 4. 未来 Phase B–F 框架索引

### Phase B — Base Model Pretraining

当前正式方案：EXP001 对标 MiniMind2（自研 104.03M），EXP002 对标 sh-lee Nanochat d12（自研 184.83M）。继续保留自研核心架构。

- 语料与 Tokenizer：HF Datasets、DataTrove、HF Tokenizers。
- 训练执行：PyTorch AMP、Accelerate、Trainer；更大规模时 DeepSpeed、Megatron。
- 评估：固定验证文本、BPB、生成质量；英文对标可研究参考 Nanochat 的 CORE 实现。
- B02 优先参考 [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html)、[CUDA Memory Management](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)、[Profiler](https://docs.pytorch.org/docs/stable/profiler.html)。

### Phase C — Supervised Fine-Tuning / Post-training

| 框架 | 用途 | 官方入口 | 关键词 |
|---|---|---|---|
| TRL | SFT、偏好优化、RL 后训练 | [文档](https://huggingface.co/docs/trl/index) · [源码](https://github.com/huggingface/trl) | `SFTTrainer`, `DPOTrainer`, `GRPOTrainer`, completion mask |
| PEFT | 参数高效微调 | [文档](https://huggingface.co/docs/peft/index) · [源码](https://github.com/huggingface/peft) | `LoraConfig`, `get_peft_model`, adapter |
| LLaMA-Factory | 配置驱动微调、模型模板、训练流程 | [文档](https://llamafactory.readthedocs.io/) · [源码](https://github.com/hiyouga/LLaMA-Factory) | SFT, LoRA, dataset format, YAML |
| Axolotl | 配置驱动的 LLM 微调与后训练 | [文档](https://docs.axolotl.ai/) · [源码](https://github.com/axolotl-ai-cloud/axolotl) | YAML, packing, chat template |
| bitsandbytes | 低比特量化及优化器相关能力 | [文档](https://huggingface.co/docs/bitsandbytes/index) | 4-bit, 8-bit, QLoRA |

SFT 是主线；LoRA 是一种训练参数策略，不等于 SFT 本身。DPO/GRPO 属于后续可选方向，不必为了使用框架改变当前路线。

### Phase D — Chat Pipeline

- [Transformers Chat Templating](https://huggingface.co/docs/transformers/chat_templating)：把 system/user/assistant 消息转换成模型实际输入序列。
- [Transformers Generation](https://huggingface.co/docs/transformers/main_classes/text_generation)：生成、停止条件、流式输出。
- [vLLM](https://docs.vllm.ai/) / [SGLang](https://docs.sglang.ai/)：推理服务、并发调度及模型服务接口。

注意：会话历史管理、上下文截断、模型 Chat Template、停止 Token 和服务端状态属于不同层次，部署推理引擎不意味着自动完成整个 Chat Pipeline。

### Phase E — Model Evaluation

| 框架 | 用途 | 官方入口 | 关键词 |
|---|---|---|---|
| lm-evaluation-harness | 标准语言模型任务评估 | [源码与指南](https://github.com/EleutherAI/lm-evaluation-harness) | tasks, few-shot, loglikelihood, accuracy |
| OpenCompass | 多任务、多模型综合评估 | [文档](https://opencompass.readthedocs.io/) · [源码](https://github.com/open-compass/opencompass) | datasets, evaluators, model adapters |
| Nanochat | 对标项目原始评估口径 | [源码](https://github.com/karpathy/nanochat) | BPB, CORE, base evaluation |

不同 benchmark 的任务集、prompt、few-shot、归一化方式不可混用。CORE 需要对齐参考版本的具体评估实现，不能将任意 harness 平均分称为 CORE。跨 Tokenizer 比较应优先统一原始文本及 BPB 统计口径；PPL 不宜直接横向比较。

### Phase F — Deployment（可选扩展）

| 场景 | 推荐工具 | 官方入口 |
|---|---|---|
| GPU 在线服务、吞吐优先 | vLLM | [文档](https://docs.vllm.ai/) |
| GPU 服务、缓存与结构化生成 | SGLang | [文档](https://docs.sglang.ai/) |
| NVIDIA GPU 专项优化 | TensorRT-LLM | [文档](https://nvidia.github.io/TensorRT-LLM/) |
| 本地 CPU/GPU 量化部署 | llama.cpp | [源码](https://github.com/ggml-org/llama.cpp) |
| API 接口、应用层封装 | FastAPI | [文档](https://fastapi.tiangolo.com/) |

自研 Checkpoint 通常不能直接交给成熟推理引擎使用，需要验证架构、权重命名、Tokenizer、配置、位置编码及缓存接口的兼容性，必要时实现模型适配器或格式转换。转换成功后还应核对 Logits 与生成结果。

## 5. 更底层的 LLM Systems Engineering 工具

| 工具 | 研究方向 | 官方入口 |
|---|---|---|
| CUDA | GPU 编程、显存层次、线程与计算核 | [文档](https://docs.nvidia.com/cuda/) |
| Triton | 自定义 GPU Kernel、Kernel Fusion | [文档](https://triton-lang.org/main/index.html) |
| PyTorch Compile | 图捕获、编译、算子融合 | [文档](https://docs.pytorch.org/docs/stable/torch.compiler.html) |
| NCCL | GPU 集合通信 | [文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/) |
| Nsight Systems | GPU/CPU 时间线、性能瓶颈 | [官方入口](https://developer.nvidia.com/nsight-systems) |

这些工具主要属于计算与性能层，不是替代完整训练框架的单一解决方案。当前 B02 先理解混合精度、显存、吞吐量和 FLOPs，再逐渐进入 Kernel 和分布式优化。

## 6. 框架之间的逻辑关系

```mermaid
flowchart TD
    A[原始语料] --> B[Datasets / DataTrove]
    B --> C[Tokenizers / SentencePiece]
    C --> D[PyTorch Data / Megatron IndexedDataset]
    D --> E[Transformers / 自定义 GPT]
    E --> F[Trainer / 自定义 Training Loop]
    G[Accelerate / DeepSpeed / Megatron / FSDP] --> F
    F --> H[Base Model Checkpoint]
    H --> I[TRL / PEFT / LLaMA-Factory]
    I --> J[Chat Model]
    H --> K[Evaluation]
    J --> K
    J --> L[Transformers Generate / vLLM / SGLang]
    L --> M[Chat API / Deployment]
    N[YAML / Hydra / OmegaConf] -.配置.-> F
    N -.配置.-> I
    O[PyTorch / CUDA / Triton] -.计算基础.-> E
    O -.计算基础.-> F
    O -.计算基础.-> L
```

## 7. 推荐学习顺序（完成当前自研项目后）

| 优先级 | 学习对象 | 学习目的 | 最小实践任务 |
|---|---|---|---|
| 1 | HF Datasets + Tokenizers | 对应 Step00–01 | 使用相同原始语料训练 BPE，检查编码效率及往返转换 |
| 2 | Transformers | 对应 Step03、Step05 | 从 Config 创建小模型，观察 Forward、Logits、generate |
| 3 | Trainer + Accelerate | 对应 Step04 | 用框架完成小规模预训练，再用 Accelerate 保留自定义循环 |
| 4 | Megatron Core 数据模块 | 深入 Step02 | 阅读 IndexedDataset 与三类索引，比较样本组织策略 |
| 5 | TRL + PEFT | Phase C | 分别实践全参数 SFT 和 LoRA SFT |
| 6 | lm-evaluation-harness | Phase E | 固定模型、评估任务、prompt 与评分口径 |
| 7 | vLLM / SGLang | Phase D/F | 加载一个受支持模型，测试 streaming 和并发请求 |
| 8 | DeepSpeed / FSDP / Megatron / Triton | 性能与大规模训练 | 根据实际显存或吞吐瓶颈选择工具开展验证 |

无需同时学习所有框架。若只选一条入门主线：**Datasets → Tokenizers → Transformers → Trainer/Accelerate → TRL/PEFT → Evaluation → vLLM**。

## 8. 项目定位与使用原则

- Application Layer：使用 LLM API、RAG、Agent 等应用技术。
- Framework Layer：使用 Transformers、Trainer、TRL、vLLM 等完成训练和部署。
- Implementation Layer：独立实现 Tokenizer、Transformer、Training Loop、KV Cache 等核心机制。这是当前项目的重点。
- Computing Layer：利用 PyTorch、CUDA、Triton 等进行计算和性能优化。

自研项目可以理解为 Mini Tokenizers + Mini Transformer + Mini Trainer + Mini Inference Engine 的组合，但不等于已经实现这些成熟框架的全部功能。

当前建议：保留 Phase A 已冻结的核心实现；Phase B 继续完成 MiniMind2 / Nanochat 的系统级 Benchmark。成熟框架先作为源码学习、性能优化和功能对照的参考，而不是立即替换全部自研代码。

## 9. 学习与查找时的注意事项

1. 先从任务索引找工具，再看官方 Quickstart、API Reference、对应源码。
2. 记录使用的版本、Git Commit、PyTorch/CUDA 兼容性和实验设置；不要直接混用不同版本教程。
3. 框架能力与自研功能是概念对应，不保证 API、Checkpoint、Tokenizer、数据语义或数值结果完全一致。
4. 本笔记以此前讨论为基础，并补充官方文档入口与检索关键词；这些示例用于学习，不是已经验证可直接运行的完整项目代码。未对所有链接逐一做连通性测试，也未安装或测试各框架。

建议存放位置：`Development_Notes/References/LLM_Framework_Reference.md`。
