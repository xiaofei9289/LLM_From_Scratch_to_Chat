# LLM From Scratch to Chat

从语料、Byte-level BPE 和 GPT 预训练开始，完成本地推理、Mid-training、SFT、多轮 Chat 和 HTTP 服务。每个 Step 都可以单独阅读，也可以顺着训练与生成入口跑完整链路。

| Step | 读什么 |
|---|---|
| 00 语料 | 固定 commit 的 HF 数据下载、流式读取、确定性划分和精确重叠审计 |
| 01 Tokenizer | 正则预切分、Pair Frequency、双向链表、最大堆、局部 BPE 更新与 tiktoken 运行时 |
| 02 数据 | 二进制 token、文档边界、三个索引、X/Y 错位、Cyclic Batch Sampler |
| 03 GPT | Embedding、RMSNorm、RoPE、GQA、SwiGLU、Transformer Block、静态 KV Cache |
| 04 训练 | 原生 PyTorch DDP、梯度累积、Muon + AdamW、学习率、严格续训 |
| 05 推理 | Prefill、逐 token Decode、采样、UTF-8 流式文本和同 prompt 批量生成 |
| 06 后训练 | 显式阶段、Mid-training packing、Assistant-only loss 与全局有效 Token 平均 |
| 07 Chat | 多轮消息、上下文预算、完整轮次裁剪、停止原因和 token 元数据 |

## 安装与最小验证

```sh
uv sync --extra hf
uv run python -m pytest -q Test/test_phase_A Test/test_phase_B Test/test_phase_C Test/test_phase_D
```

带 CUDA 的正式运行按照 [训练验收说明](README_Final_Training_Readiness.md) 配置。在本机执行双进程 CPU DDP 检查：

```sh
uv run torchrun --standalone --nproc-per-node=2 \
  -m Workflows.Phase_B_Base_Model_Scaling.workflow00_verify_ddp_runtime --device cpu
```

## 准备数据和预训练

复制一份 `Experiment_Settings/pretraining_configures/` 下的实验 YAML，填写 `preparation.source.train_source` 和可选的 `val_source`。两者可设为本地文件或目录。发布时写入实际 tokenizer、数据文件和训练索引的身份。

```sh
uv run python -m Workflows.Phase_B_Base_Model_Scaling.workflow05_prepare_experiment_data \
  --config ./experiment.yaml --prepared-dir ./outputs/prepared_revised

uv run python -m Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment \
  --config ./outputs/prepared_revised/prepared_experiment.yaml \
  --mode pilot --run-id revised_pilot --pilot-steps 5 --device cpu
```

多分片数据准备可用 `--shard-cache-dir` 复用已校验的审计和编码分片。

预训练入口从 torchrun 获取 rank 和设备拓扑。续训使用同一个 run 的最新 Checkpoint 和相同配置。新版 Tokenizer、Dataset 和 Checkpoint 使用新格式，按照语料 → Tokenizer → Dataset → Base → Mid-training / SFT 的顺序重新生成训练产物。原始语料仍可复用。

## Base 续写、SFT 与 Chat

```sh
uv run python -m Step05_inference_pipeline.inference05_run \
  --checkpoint ./base.pt --tokenizer ./tokenizer.json \
  --prompt "Once upon a time" --max-new-tokens 32
```

Base 续写超过模型上下文时会重算滑动窗口。Chat 以模型窗口限制总预算，并优先裁掉最早的完整轮次。SFT 和对话入口见 [SFT 使用说明](README_SFT_DPP.md)。

Serving 使用 FastAPI/Uvicorn。按 [Serving README](Serving/README.md) 安装服务依赖并传入新版 SFT 资产。正式评测和服务可以用 `workflow02_reference_models --experiment exp001 --assets …` 绑定重训后的 Base、SFT 与 Tokenizer。历史开发过程和冻结验收证据分别在 `Development_Notes/` 与 `Verification_Evidence/`。
