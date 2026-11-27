# D00 — Independent Chat Generation（最小接口候选）

Chat Engine 独立于 SFT Training Loop，并共享 Step06 Token-level renderer、Step05 loader/Token Generator。训练完成的 SFT Checkpoint 必须有兼容 stage、template_version 与 tokenizer identity。Base Generation 原入口仍能加载旧 Base 权重；不在原 Generation Loop 中添加 Chat 分支。

```mermaid
flowchart LR
    A[Messages] --> B[Same Chat Renderer]
    B --> C[Prompt Token IDs + assistant_start]
    C --> D[Step05 Prefill/Decode + Sampling + KV Cache]
    D --> E[assistant_end / budget]
    E --> F[Decode / UTF8 streaming]
    F --> G[Assistant reply]
    G --> H[CLI history]
```

- `chat01_engine.py`：`chat(messages)` 与 `stream(messages)`。禁止生成其他控制 Token，只允许 assistant_end 作为停止标记，底层不返回该标记；UTF-8 增量解码避免把半个字符当成完整字符。输入轮次交替，返回正文，不包含提示词。
- `chat02_cli.py`：最小可交互历史记录，`/reset`、`/quit`；若生成空答复，不添加不完整历史。严格限制 `prompt tokens + max_new_tokens <= context_length`，超长报错，用户手动 reset/移除旧完整轮次；第一版不自动丢弃 system 或对话，不依赖滑窗截断。
- `chat03_evaluate.py`：固定 prompts 的 greedy generation，记录 checkpoint、词表、模板、prompts SHA256 和生成预算；不是自动评分。多轮 prompt 必须以 user 结束。

未实现不同 prompts 的并发调度、服务部署、工具调用、自动历史压缩。现有 Batch Generator 是同一 Prompt 的多采样能力，不等于多用户并发服务。当前是 Phase C 所需的最小 Chat 验证能力，不代表完整 Phase D/E/F 已完成；正式 SFT checkpoint 的真实 tokenizer 加载与 EOS/streaming/多轮功能需实测。
