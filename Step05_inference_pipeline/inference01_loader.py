"""从新 Checkpoint 恢复结构与权重，并核对同一份 Tokenizer。"""
from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline05_checkpoint import load_model_weights, read_checkpoint
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import get_device

from .inference00_config import InferenceConfig


def load_for_inference(config: InferenceConfig, *, require_sft_template=None):
    tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
    checkpoint = read_checkpoint(config.checkpoint_path)
    if checkpoint.get("tokenizer_sha256") != tokenizer.fingerprint:
        raise ValueError("Tokenizer 与训练时不一致，或 Checkpoint 缺少 Tokenizer 指纹。")
    task = checkpoint.get("task_identity") or {}
    if require_sft_template is not None and (task.get("stage"), task.get("template_version")) != ("sft", require_sft_template):
        raise ValueError("Chat requires compatible SFT checkpoint and Tokenizer.")
    model_config = BaseModelConfig(**checkpoint["model_config"])
    if model_config.vocab_size != len(tokenizer.vocab):
        raise ValueError("Tokenizer 词表大小与 Checkpoint 模型不一致。")
    model = GPT(model_config)
    load_model_weights(model, checkpoint["model"])
    return model.to(get_device(config.device)).eval(), tokenizer, checkpoint["global_step"]
