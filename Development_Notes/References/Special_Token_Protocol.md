# Special Token Protocol — 预训练与后续 SFT / Chat 的边界

> B06.12 建议采用方案 A，保持当前词表协议，正式 Tokenizer 训练前确认。不是新增算法或改变既有 Token ID。

## 当前源码协议（保持不变）

`Step01_tokenizer/tokenizer01_bpe_core.py` 的 SPECIAL_TOKENS 顺序：`<|bos|>`、`<|user_start|>`、`<|user_end|>`、`<|assistant_start|>`、`<|assistant_end|>`、`<|python_start|>`、`<|python_end|>`、`<|output_start|>`、`<|output_end|>`。训练普通 BPE 后再为这些标记分配 ID，具体 ID 取决于最终 vocab。不要手写 ID；从实际 Tokenizer 获取并保留指纹。

`Step02_data/data07_prepare_dataset.py` 为每篇预训练文档添加 BOS，不添加 EOS；下一篇文档的 BOS 标识边界，不等价于显式终止标签。保持原有跨文档索引与训练行为。

Step05 默认 `stop_at_eos=False`，普通生成根据长度停止且禁止采样特殊标记。`stop_at_eos=True` 要求词表实际存在 `<|eos|>`，当前词表不具备，不应开启。

## 后续阶段待实现

Phase C 定义共享 Chat Template、角色标记、assistant-only label mask，明确 assistant_end 需要监督；如需 padding，可设计既有 token 配合 attention/label mask 的策略，或在正式词表训练前另行明确 PAD 协议。当前不增加 EOS/PAD、不宣称 SFT 或对话停止已实现。

Phase D 扩展通用 stop-token 接口，使 `<|assistant_end|>` 成为允许生成且终止回答的标记；其他角色标记按对话协议控制。不要为此立即改变已验证的基础推理。

若后来决定改变特殊标记清单/顺序，需重新检查词表、Dataset、模型 embedding 和 checkpoint 的一致性。在正式训练前冻结协议，训练后不静默修改。最终用户确认和实际词表验收仍留到 Cloud Readiness。
