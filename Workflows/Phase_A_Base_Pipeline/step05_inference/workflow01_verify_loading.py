"""验证新版 Checkpoint 的推理加载。"""
import argparse

import torch

from Step04_training_pipeline.pipeline05_checkpoint import read_checkpoint
from Step05_inference_pipeline.inference00_config import InferenceConfig
from Step05_inference_pipeline.inference04_engine import InferenceEngine


def inference_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    return parser


def load_engine(args):
    return InferenceEngine(InferenceConfig(
        checkpoint_path=args.checkpoint, tokenizer_path=args.tokenizer,
        device=args.device, max_new_tokens=args.max_new_tokens,
    ))


def main():
    args = inference_parser(__doc__).parse_args()
    engine = load_engine(args)
    checkpoint = read_checkpoint(args.checkpoint)
    assert engine.checkpoint_step == checkpoint["global_step"] and not engine.model.training
    assert engine.tokenizer.fingerprint == checkpoint["tokenizer_sha256"]
    for name, tensor in engine.model.state_dict().items():
        torch.testing.assert_close(tensor.cpu(), checkpoint["model"][name], rtol=0, atol=0)
    print(f"PASS — restored step {engine.checkpoint_step} and verified all weights")


if __name__ == "__main__":
    main()
