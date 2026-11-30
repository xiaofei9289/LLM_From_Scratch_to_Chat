"""加载 Tokenizer、模型配置和模型权重。"""

import torch

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from .inference00_config import InferenceConfig, build_model_config


def load_for_inference(config: InferenceConfig, *, require_sft_template: str | None = None):
    """返回 (model, tokenizer, checkpoint_step)，不加载优化器。"""

    tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
    checkpoint = torch.load(config.checkpoint_path, map_location="cpu", weights_only=True)

    if require_sft_template is not None:
        task = checkpoint.get("task_identity") or {}
        if (task.get("stage") != "sft" or task.get("template_version") != require_sft_template
                or checkpoint.get("tokenizer_sha256") != tokenizer.fingerprint
                or not checkpoint.get("model_config")):
            raise ValueError("Chat requires compatible SFT checkpoint and Tokenizer")

    # 新 Checkpoint 自动恢复模型结构，旧版仍可使用原来的小模型配置。
    saved_config = checkpoint.get("model_config")
    if saved_config is not None:
        model_config = BaseModelConfig(**saved_config)
    else:
        model_config = build_model_config(vocab_size=len(tokenizer.vocab))

    if model_config.vocab_size != len(tokenizer.vocab):
        raise ValueError("Tokenizer 词表大小与 Checkpoint 模型不一致。")

    # 仅未绑定 Tokenizer 的旧版/合成权重允许缺少指纹。
    saved_hash = checkpoint.get("tokenizer_sha256")
    training_config = checkpoint.get("training_config") or {}
    if (training_config.get("tokenizer_path") is not None
            or checkpoint.get("task_identity") is not None) and not saved_hash:
        raise ValueError("Checkpoint 缺少训练时绑定的 Tokenizer 指纹。")
    if saved_hash is not None and saved_hash != tokenizer.fingerprint:
        raise ValueError("Tokenizer 与训练时不一致，请检查 tokenizer.json。")

    model = GPT(model_config)
    weights = checkpoint["model"]
    if model_config.tie_weights:
        embedding = weights.get("embedding.embedding.weight")
        head = weights.get("lm_head.weight")
        if isinstance(embedding, torch.Tensor) and isinstance(head, torch.Tensor):
            if embedding.dtype != head.dtype or not torch.equal(embedding, head):
                raise ValueError("Checkpoint tied weights disagree: embedding / lm_head")
    model.load_state_dict(weights)

    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if config.device == "auto" else config.device
    model = model.to(device)
    model.eval()
    return model, tokenizer, checkpoint["global_step"]
