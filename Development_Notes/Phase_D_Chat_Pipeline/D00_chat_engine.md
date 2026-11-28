# D00 — Independent Chat Generation（最小接口技术验收通过）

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

未实现不同 prompts 的并发调度、服务部署、工具调用、自动历史压缩。现有 Batch Generator 是同一 Prompt 的多采样能力，不等于多用户并发服务。当前是 Phase C 所需的最小 Chat 验证能力，不代表完整 Phase D/E/F 已完成；真实 EXP001 短程 SFT checkpoint 与 tokenizer 加载、生成及 streaming 接口已通过；正式 SFT checkpoint 的多轮质量与完整 Phase D 仍需实测。

## 2026-11-27 — C07 真实模型 Chat 接口验收

- 双卡短程 SFT step4 产物加载成功；共享模板 `messages_v1_system_into_user_assistant_end`，固定 prompts 生成 2 条，max_new_tokens=16。
- `REAL_EVAL_AND_CHAT_INTERFACE_PASS (quality requires human review)`。输出记录 `/root/rivermind-data/sft_verification/C_PreC08/20261127T143411_077434Z/real/chat_generation.json`。CPU 单测的角色、停止、模板与 UTF-8 逻辑通过；目标机实际生成内容尚未取得，不能断言回答质量。
- 最小接口可随 Phase C 阶段性冻结。正式模型、EOS 行为的实际质量、真实多轮能力、历史策略、并发与部署验收仍待后续阶段。未授权 C08。详见 [Phase C 验收](../Phase_C_SFT/C01_C07_pre_c08_verification.md)。
