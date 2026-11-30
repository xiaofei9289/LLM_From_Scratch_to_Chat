"""独立 SFT 入口：继承 Base 权重或严格恢复 SFT，不恢复 Base optimizer。"""
import argparse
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
from .post03_sft_data import verify_sft_data
from .post04_sft_dataset import SFTDataset
from .post05_sft_trainer import SFTTrainer, SFTMonitor


def run_sft(base_checkpoint, dataset_dir, config: TrainingConfig, *, resume_path=None,
            num_workers=0, stop_after_step=None, tokenizer=None):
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
        parent, parent_sha = read_parent_checkpoint(base_checkpoint, tokenizer.fingerprint)
        model_config = BaseModelConfig(**parent["model_config"])
        if model_config.vocab_size != len(tokenizer.vocab):
            raise ValueError("Base Model vocabulary size mismatch")
        # 各 rank 读取父文件；Rank 0 校验全部数据文件，广播身份/错误。
        data_sha = run_on_main(lambda: verify_sft_data(
            dataset_dir, tokenizer.fingerprint, model_config.context_length),
            "SFT dataset verification", distributed=runtime.config.dp_size > 1)
        task = {"stage": "sft", "template_version": TEMPLATE_VERSION,
                "parent_checkpoint_sha256": parent_sha, "loss_normalization": "global_token_mean",
                "optimizer": "adamw", "dataset_order": "numpy_pcg64_permutation_v1",
                "num_workers": num_workers, "device_type": runtime.device.type,
                "dp_size": runtime.config.dp_size, "numpy_version": str(np.__version__)}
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-checkpoint", "dataset", "config"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--stop-after-step", type=int)
    args = parser.parse_args()
    fields = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if "betas" in fields:
        fields["betas"] = tuple(fields["betas"])
    run_sft(args.base_checkpoint, args.dataset, TrainingConfig(**fields), resume_path=args.resume,
            num_workers=args.num_workers, stop_after_step=args.stop_after_step)


if __name__ == "__main__":
    main()
