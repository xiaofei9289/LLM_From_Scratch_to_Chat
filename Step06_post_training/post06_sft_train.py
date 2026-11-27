"""独立 SFT 入口：继承 Base 权重或严格恢复 SFT，不恢复 Base optimizer。"""
import argparse
import os
from contextlib import nullcontext
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
import yaml

from Step02_data.data06_data_loader import build_cyclic_dataloader, build_dataloader
from Step03_model.model00_configure.model00_config import BaseModelConfig
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline03_optimizer import build_optimizers
from Step04_training_pipeline.pipeline05_checkpoint import read_parent_checkpoint
from Step04_training_pipeline.pipeline09_parallelism.parallel01_configure import ParallelConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import initialize_parallel, cleanup_parallel
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import wrap_data_parallel
from .post02_chat_template import TEMPLATE_VERSION
from .post03_sft_data import verify_sft_data
from .post04_sft_dataset import SFTDataset
from .post05_sft_trainer import SFTTrainer, SFTMonitor


def run_sft(base_checkpoint, dataset_dir, config: TrainingConfig, *, resume_path=None,
            num_workers=0, stop_after_step=None, tokenizer=None):
    """单设备或 torchrun Native DDP；正式数据/父 checkpoint 必须为不可变文件。"""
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
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        parent, parent_sha = read_parent_checkpoint(base_checkpoint, tokenizer.fingerprint)
        model_config = BaseModelConfig(**parent["model_config"])
        if model_config.vocab_size != len(tokenizer.vocab):
            raise ValueError("Base Model vocabulary size mismatch")
        # 各 rank 读取父文件；Rank 0 校验全部数据文件，广播身份/错误。
        result = [None, None]
        if runtime.is_main:
            try:
                result[0] = verify_sft_data(dataset_dir, tokenizer.fingerprint, model_config.context_length)
                output = Path(config.checkpoint_dir).resolve()
                if output == Path(base_checkpoint).resolve().parent:
                    raise ValueError("SFT output directory must differ from Base checkpoint directory")
                existing = list(output.glob("checkpoint_step_*.pt"))
                if resume_path is None and (existing or (output / "training_metrics.csv").exists()):
                    raise FileExistsError("SFT requires a new output directory")
                if resume_path is not None:
                    resume = Path(resume_path).resolve()
                    if resume.parent != output or resume not in existing or any(
                            int(p.stem.rsplit("_", 1)[-1]) > int(resume.stem.rsplit("_", 1)[-1]) for p in existing):
                        raise ValueError("Resume the latest SFT checkpoint in its original output directory")
            except Exception as exc:
                result[1] = f"{type(exc).__name__}: {exc}"
        if runtime.config.dp_size > 1:
            dist.broadcast_object_list(result, src=0)
        if result[1]:
            raise ValueError(result[1])
        data_sha = result[0]
        task = {"stage": "sft", "template_version": TEMPLATE_VERSION,
                "parent_checkpoint_sha256": parent_sha, "loss_normalization": "global_token_mean",
                "optimizer": "adamw", "dataset_order": "numpy_pcg64_permutation_v1",
                "num_workers": num_workers, "device_type": runtime.device.type,
                "dp_size": runtime.config.dp_size, "numpy_version": str(np.__version__)}
        raw_model = GPT(model_config)
        raw_model.load_state_dict(parent["model"])
        del parent
        raw_model.to(runtime.device)
        if config.compile_model:
            raw_model.compile()
        model = wrap_data_parallel(raw_model, runtime, gradient_as_bucket_view=config.gradient_as_bucket_view,
                                   gradient_communication=config.gradient_communication)
        pad = tokenizer.encode_special("<|bos|>")  # 仅右 padding；对应 labels 全为 -100。
        root = Path(dataset_dir).resolve()
        train = SFTDataset(root / "train", model_config.context_length, pad, shuffle_seed=config.seed)
        train_loader = build_cyclic_dataloader(train, config.micro_batch_size, num_workers,
            seed=config.seed, rank=runtime.dp_rank, world_size=runtime.config.dp_size,
            pin_memory=config.pin_memory and runtime.device.type == "cuda", persistent_workers=config.persistent_workers)
        val_loader = None
        if runtime.is_main:
            val = SFTDataset(root / "val", model_config.context_length, pad)
            val_loader = build_dataloader(val, config.eval_batch_size or config.micro_batch_size,
                num_workers=num_workers, pin_memory=config.pin_memory and runtime.device.type == "cuda",
                persistent_workers=config.persistent_workers)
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
