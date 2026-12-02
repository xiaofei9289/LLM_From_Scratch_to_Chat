"""独立 SFT 入口：继承 Base 权重或严格恢复 SFT，不恢复 Base optimizer。"""
import argparse
import json
import re
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import yaml

from Step02_data.data06_data_loader import build_cyclic_dataloader, build_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline05_checkpoint import read_parent_checkpoint, validate_training_output
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import (initialize_parallel, cleanup_parallel, set_seed, run_on_main)
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel
from .post02_chat_template import TEMPLATE_VERSION
from .post03_sft_data import verify_sft_data, verify_post_training_data
from .post04_sft_dataset import SFTDataset
from .post05_sft_trainer import SFTTrainer, SFTMonitor


def run_post_training(base_checkpoint, dataset_dir, config: TrainingConfig, *,
                      stage, parent_stage, scope, parent_sha256, parent_steps,
                      dataset_sha256, parent_dataset_sha256=None, parent_base_sha256=None,
                      resume_path=None, num_workers=0, stop_after_step=None, tokenizer=None):
    """Explicit pinned stage transition; shares all runtime code with legacy SFT."""
    if (parent_stage, stage) not in {("base", "mid_training"), ("base", "sft"), ("mid_training", "sft")}:
        raise ValueError("Illegal post-training stage transition")
    if scope not in ("pilot", "formal"):
        raise ValueError("Invalid training scope")
    if not isinstance(dataset_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", dataset_sha256):
        raise ValueError("Invalid dataset SHA256")
    policy = dict(target_stage=stage, parent_stage=parent_stage, scope=scope,
                  expected_parent_sha256=parent_sha256, expected_parent_steps=parent_steps,
                  expected_parent_dataset_sha256=parent_dataset_sha256,
                  expected_parent_base_sha256=parent_base_sha256,
                  expected_parent_template_version=TEMPLATE_VERSION if parent_stage == "mid_training" else None)
    return _run(base_checkpoint, dataset_dir, config, policy=policy,
                dataset_sha256=dataset_sha256, resume_path=resume_path,
                num_workers=num_workers, stop_after_step=stop_after_step, tokenizer=tokenizer)


def run_sft(base_checkpoint, dataset_dir, config: TrainingConfig, *, resume_path=None,
            num_workers=0, stop_after_step=None, tokenizer=None):
    """Legacy Base -> SFT entry; preserves old task identity and resume format."""
    return _run(base_checkpoint, dataset_dir, config, resume_path=resume_path,
                num_workers=num_workers, stop_after_step=stop_after_step, tokenizer=tokenizer)


def _run(base_checkpoint, dataset_dir, config, *, policy=None, dataset_sha256=None,
         resume_path=None, num_workers=0, stop_after_step=None, tokenizer=None):
    """单设备或 torchrun Native DDP；正式数据/父 checkpoint 必须为不可变文件。"""
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if stop_after_step is not None and (type(stop_after_step) is not int
                                       or not 0 < stop_after_step < config.max_steps):
        raise ValueError("Invalid stop_after_step for SFT")
    if config.tokenizer_path is None:
        raise ValueError("SFT requires Tokenizer path")
    if config.gradient_communication != "fp32":
        raise ValueError("SFT v1 requires FP32 gradient communication")
    if tokenizer is None:
        from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
        tokenizer = ByteLevelBPETokenizer.load(config.tokenizer_path)
    runtime = initialize_parallel(ParallelConfig(world_size=int(os.environ.get("WORLD_SIZE", "1"))),
                                  config.device, deterministic=config.deterministic)
    try:
        def check_output():
            if Path(config.checkpoint_dir).resolve() == Path(base_checkpoint).resolve().parent:
                raise ValueError("SFT output directory must differ from Base checkpoint directory")
            validate_training_output(config.checkpoint_dir, resume_path, require_local_resume=True)
        run_on_main(check_output, "SFT output check", distributed=runtime.config.dp_size > 1)
        set_seed(config.seed)
        parent, parent_sha = read_parent_checkpoint(base_checkpoint, tokenizer.fingerprint, **(policy or {}))
        model_config = BaseModelConfig(**parent["model_config"])
        if model_config.vocab_size != len(tokenizer.vocab):
            raise ValueError("Base Model vocabulary size mismatch")
        # 各 rank 读取父文件；Rank 0 校验全部数据文件，广播身份/错误。
        def verify_data():
            if policy is None:
                return verify_sft_data(dataset_dir, tokenizer.fingerprint, model_config.context_length)
            return verify_post_training_data(dataset_dir, tokenizer, model_config.context_length,
                stage=policy["target_stage"], expected_sha256=dataset_sha256)
        data_sha = run_on_main(verify_data, "SFT dataset verification",
                               distributed=runtime.config.dp_size > 1)
        task = {"stage": "sft", "template_version": TEMPLATE_VERSION,
                "parent_checkpoint_sha256": parent_sha, "loss_normalization": "global_token_mean",
                "optimizer": "adamw", "dataset_order": "numpy_pcg64_permutation_v1",
                "num_workers": num_workers, "device_type": runtime.device.type,
                "dp_size": runtime.config.dp_size, "numpy_version": str(np.__version__)}
        if policy is not None:
            stage = policy["target_stage"]
            task.update(stage=stage, scope=policy["scope"],
                        objective="all_nonpadding_next_token_except_bos" if stage == "mid_training" else "assistant_only",
                        parent_stage=policy["parent_stage"], parent_steps=policy["expected_parent_steps"],
                        parent_dataset_sha256=policy["expected_parent_dataset_sha256"],
                        parent_base_sha256=policy["expected_parent_base_sha256"])
        raw_model = GPT(model_config)
        weights = parent["model"]
        if model_config.tie_weights:
            embedding = weights.get("embedding.embedding.weight")
            head = weights.get("lm_head.weight")
            if isinstance(embedding, torch.Tensor) and isinstance(head, torch.Tensor):
                if embedding.dtype != head.dtype or not torch.equal(embedding, head):
                    raise ValueError("Base Checkpoint tied weights disagree: embedding / lm_head")
        raw_model.load_state_dict(weights)
        del weights
        del parent
        raw_model.to(runtime.device)
        if config.compile_model:
            raw_model.compile()
        model = wrap_data_parallel(raw_model, runtime, gradient_as_bucket_view=config.gradient_as_bucket_view,
                                   gradient_communication=config.gradient_communication)
        pad = tokenizer.encode_special("<|bos|>")  # 仅右 padding；对应 labels 全为 -100。
        root = Path(dataset_dir).resolve()
        train = SFTDataset(root / "train", model_config.context_length, pad, shuffle_seed=config.seed,
                           vocab_size=model_config.vocab_size)
        train_loader = build_cyclic_dataloader(train, config.micro_batch_size, num_workers,
            seed=config.seed, rank=runtime.dp_rank, world_size=runtime.config.dp_size,
            pin_memory=config.pin_memory and runtime.device.type == "cuda", persistent_workers=config.persistent_workers)
        val_loader = None
        def initialize_validation():
            nonlocal val_loader
            val = SFTDataset(root / "val", model_config.context_length, pad,
                             vocab_size=model_config.vocab_size)
            val_loader = build_dataloader(val, config.eval_batch_size or config.micro_batch_size,
                num_workers=num_workers, pin_memory=config.pin_memory and runtime.device.type == "cuda",
                persistent_workers=config.persistent_workers)
        run_on_main(initialize_validation, "SFT validation loader initialization",
                    distributed=runtime.config.dp_size > 1, return_result=False)
        optimizers = build_optimizers(raw_model, config, adamw_only=True)
        if any(opt.state for opt in optimizers.values()):
            raise ValueError("New stage optimizer must be empty before resume")
        trainer = SFTTrainer(model, train_loader, val_loader, optimizers, config, data_sha,
                             tokenizer.fingerprint, task)
        if resume_path is not None:
            trainer.resume(resume_path)
        monitor = (SFTMonitor(trainer, Path(config.checkpoint_dir) / "training_metrics.csv", resume=resume_path is not None)
                   if config.log_csv or config.wandb_project else nullcontext())
        with monitor as active:
            trainer.train(stop_after_step=stop_after_step, monitor=active)
        return trainer.global_step
    finally:
        cleanup_parallel()


def load_training_config(path):
    """Strict JSON for new workflows; preserve historical YAML CLI behavior."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate configuration field: {key}")
                result[key] = value
            return result
        def invalid_constant(value):
            raise ValueError(f"Nonfinite JSON constant: {value}")
        fields = json.loads(raw, object_pairs_hook=unique, parse_constant=invalid_constant)
    elif path.suffix.lower() in (".yaml", ".yml"):
        fields = yaml.safe_load(raw)
    else:
        raise ValueError("Training configuration must be JSON or YAML")
    if not isinstance(fields, dict):
        raise ValueError("Training configuration must be an object")
    if "betas" in fields:
        if not isinstance(fields["betas"], (list, tuple)):
            raise ValueError("betas must be an array")
        fields["betas"] = tuple(fields["betas"])
    return TrainingConfig(**fields)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-checkpoint", "dataset", "config"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    run_sft(args.base_checkpoint, args.dataset, load_training_config(args.config), resume_path=args.resume,
            num_workers=args.num_workers, stop_after_step=args.stop_after_step)


if __name__ == "__main__":
    main()
