"""Start or resume an explicitly identified Mid-training or SFT task."""
import argparse
from pathlib import Path
import re

import numpy as np
import yaml

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline05_checkpoint import (
    MID_OBJECTIVE, SFT_OBJECTIVE, load_model_weights, read_parent_checkpoint, validate_training_output,
)
from Step04_training_pipeline.pipeline08_pretrain import build_training_loaders, run_training
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import (
    cleanup_parallel, initialize_parallel, run_on_main, set_seed,
)
from .post02_chat_template import TEMPLATE_VERSION
from .post03_sft_data import POST_TRAINING_STAGES, verify_post_training_data
from .post04_sft_dataset import SFTDataset


TRANSITIONS = {("base", "mid_training"), ("base", "sft"), ("mid_training", "sft")}


def run_post_training(
    parent_checkpoint, dataset_dir, config, *, stage, parent_stage, scope, parent_sha256,
    parent_steps, dataset_sha256, parent_dataset_sha256=None, parent_base_sha256=None,
    resume_path=None, num_workers=0, stop_after_step=None, tokenizer=None, formal_identity=None,
):
    if (parent_stage, stage) not in TRANSITIONS or scope not in ("pilot", "formal"):
        raise ValueError("Invalid post-training transition or scope.")
    pins = [parent_sha256, dataset_sha256]
    if parent_stage == "mid_training":
        pins += [parent_dataset_sha256, parent_base_sha256]
    elif parent_dataset_sha256 is not None or parent_base_sha256 is not None:
        raise ValueError("Parent lineage pins require a Mid-training parent.")
    if any(not isinstance(pin, str) or not re.fullmatch(r"[0-9a-f]{64}", pin) for pin in pins):
        raise ValueError("Post-training requires exact SHA256 identities.")
    if type(parent_steps) is not int or parent_steps < 1:
        raise ValueError("Parent step budget must be positive.")
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    if stop_after_step is not None and (type(stop_after_step) is not int or not 0 < stop_after_step < config.max_steps):
        raise ValueError("Invalid stop_after_step for post-training.")
    if config.tokenizer_path is None:
        raise ValueError("Post-training requires Tokenizer path.")
    output = Path(config.checkpoint_dir).resolve()
    if (output.parent / "training_plan.json").is_file() and formal_identity is None:
        raise ValueError("Use workflow02_prepare_formal_sft train for a frozen SFT plan.")

    runtime = initialize_parallel(config.device, deterministic=config.deterministic)
    distributed = runtime.world_size > 1
    try:
        def check_output():
            if output == Path(parent_checkpoint).resolve().parent:
                raise ValueError("Post-training output directory must differ from the parent checkpoint directory.")
            validate_training_output(output, resume_path, require_local_resume=True)

        run_on_main(check_output, "Post-training output check", distributed=distributed)
        if tokenizer is None:
            tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
        parent, _ = read_parent_checkpoint(
            parent_checkpoint, tokenizer.fingerprint, parent_stage=parent_stage, scope=scope,
            expected_sha256=parent_sha256, expected_steps=parent_steps,
            expected_dataset_sha256=parent_dataset_sha256, expected_base_sha256=parent_base_sha256,
            template_version=TEMPLATE_VERSION,
        )
        model_config = BaseModelConfig(**parent["model_config"])
        if model_config.vocab_size != len(tokenizer.vocab):
            raise ValueError("Parent model vocabulary size mismatch.")
        context = model_config.context_length
        run_on_main(lambda: verify_post_training_data(
            dataset_dir, tokenizer, context, stage=stage, expected_sha256=dataset_sha256,
        ), "Post-training dataset verification", distributed=distributed)
        if formal_identity is not None:
            assets = dict(base_checkpoint_sha256=parent_sha256, tokenizer_sha256=tokenizer.fingerprint,
                          dataset_sha256=dataset_sha256)
            if formal_identity["assets"] != assets:
                raise ValueError("Parent, Tokenizer or dataset differs from the formal plan.")

        task = dict(stage=stage, scope=scope, objective=MID_OBJECTIVE if stage == "mid_training" else SFT_OBJECTIVE,
                    template_version=TEMPLATE_VERSION, parent_stage=parent_stage,
                    parent_checkpoint_sha256=parent_sha256, parent_steps=parent_steps,
                    parent_dataset_sha256=parent_dataset_sha256, parent_base_sha256=parent_base_sha256,
                    loss_normalization="global_token_mean", dataset_order="numpy_pcg64_permutation_v1",
                    num_workers=num_workers, numpy_version=str(np.__version__))
        root = Path(dataset_dir).resolve()
        pad = tokenizer.encode_special("<|bos|>")

        def dataset(split):
            seed = config.seed if split == "train" else None
            return SFTDataset(root / split, context, pad, shuffle_seed=seed, vocab_size=model_config.vocab_size)

        set_seed(config.seed)
        train, val = build_training_loaders(
            dataset, config, num_workers, runtime.rank, runtime.world_size,
            config.pin_memory and runtime.device.type == "cuda",
        )
        raw_model = GPT(model_config)
        load_model_weights(raw_model, parent["model"])
        del parent
        return run_training(raw_model, config, runtime, train, val, data_sha=dataset_sha256,
                            tokenizer_sha=tokenizer.fingerprint, task=task,
                            resume_path=resume_path, stop_after_step=stop_after_step,
                            formal_identity=formal_identity)
    finally:
        cleanup_parallel()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=POST_TRAINING_STAGES, required=True)
    parser.add_argument("--parent-stage", choices=("base", "mid_training"), required=True)
    parser.add_argument("--scope", choices=("pilot", "formal"), required=True)
    for name in ("parent-checkpoint", "parent-sha256", "dataset", "dataset-sha256", "config"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--parent-steps", type=int, required=True)
    parser.add_argument("--parent-dataset-sha256")
    parser.add_argument("--parent-base-sha256")
    parser.add_argument("--resume")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    fields = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run_post_training(
        args.parent_checkpoint, args.dataset, TrainingConfig(**fields),
        stage=args.stage, parent_stage=args.parent_stage, scope=args.scope, parent_sha256=args.parent_sha256,
        parent_steps=args.parent_steps, dataset_sha256=args.dataset_sha256,
        parent_dataset_sha256=args.parent_dataset_sha256, parent_base_sha256=args.parent_base_sha256,
        resume_path=args.resume, num_workers=args.num_workers, stop_after_step=args.stop_after_step,
    )


if __name__ == "__main__":
    main()
