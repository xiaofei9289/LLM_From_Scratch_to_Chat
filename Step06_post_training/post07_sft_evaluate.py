"""独立 SFT 定量评估：Assistant NLL/PPL，不依赖 Chat 上层。"""
import argparse
import json
import math
from pathlib import Path

from Step04_training_pipeline.pipeline06_evaluator import evaluate
from Step02_data.data06_data_loader import build_dataloader
from Step05_inference_pipeline.inference00_config import InferenceConfig
from .post02_chat_template import TEMPLATE_VERSION
from .post03_sft_data import verify_sft_data, sha256_file
from .post04_sft_dataset import SFTDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "dataset", "output"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("batch-size must be positive")
    output = Path(args.output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    from Step05_inference_pipeline.inference01_loader import load_for_inference
    checkpoint_sha = sha256_file(args.checkpoint)
    model, tokenizer, step = load_for_inference(InferenceConfig(checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer, device=args.device), require_sft_template=TEMPLATE_VERSION)
    length = model.config.context_length
    data_sha = verify_sft_data(args.dataset, tokenizer.fingerprint, length)
    dataset = SFTDataset(Path(args.dataset) / "val", length, tokenizer.encode_special("<|bos|>"),
                         vocab_size=model.config.vocab_size)
    metrics = evaluate(model, build_dataloader(dataset, args.batch_size), next(model.parameters()).device)
    if not math.isfinite(metrics["val_loss"]) or not math.isfinite(metrics["perplexity"]):
        raise ValueError("Non-finite SFT evaluation metrics")
    if sha256_file(args.checkpoint) != checkpoint_sha:
        raise ValueError("Checkpoint changed during SFT evaluation")
    result = {"checkpoint_step": step, "checkpoint_sha256": checkpoint_sha,
              "tokenizer_sha256": tokenizer.fingerprint, "evaluation_dataset_sha256": data_sha,
              "template_version": TEMPLATE_VERSION, "precision": "fp32",
              "assistant_loss": metrics["val_loss"], "assistant_ppl": metrics["perplexity"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)
    print(result)


if __name__ == "__main__":
    main()
