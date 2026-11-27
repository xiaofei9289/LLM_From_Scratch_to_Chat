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

    # 旧 Checkpoint 没有指纹，跳过此项检查。
    saved_hash = checkpoint.get("tokenizer_sha256")
    if saved_hash is not None and saved_hash != tokenizer.fingerprint:
        raise ValueError("Tokenizer 与训练时不一致，请检查 tokenizer.json。")

    model = GPT(model_config)
    model.load_state_dict(checkpoint["model"])

    device = (
        "cuda" if torch.cuda.is_available() else "cpu"
    ) if config.device == "auto" else config.device
    model = model.to(device)
    model.eval()
    return model, tokenizer, checkpoint["global_step"]
