"""Pretraining data entry and shared single-device/DDP training setup."""
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist

from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
from Step02_data.data05_get_dataset import GPTDataset
from Step02_data.data06_data_loader import build_cyclic_dataloader, build_dataloader
from Step02_data.data09_dataset_manifest import dataset_fingerprint
from Step03_model.model03_GPT_model.gpt_model import GPT

from .pipeline03_optimizer import build_optimizers
from .pipeline05_checkpoint import base_task, validate_training_output
from .pipeline07_base_trainer import Trainer
from .pipeline09_parallelism.parallel02_runtime import (
    cleanup_parallel, deterministic_runtime_state, initialize_parallel, run_on_main,
    set_seed, wrap_data_parallel,
)
from .pipeline10_monitor import TrainingMonitor


def build_training_loaders(dataset, config, num_workers, rank, world_size, pin_memory, use_validation=True):
    options = dict(num_workers=num_workers, seed=config.seed, pin_memory=pin_memory,
                   persistent_workers=config.persistent_workers)
    train = build_cyclic_dataloader(dataset("train"), config.micro_batch_size,
                                    rank=rank, world_size=world_size, **options)
    validation = None

    def load_validation():
        nonlocal validation
        validation = build_dataloader(dataset("val"), config.eval_batch_size or config.micro_batch_size, **options)

    if use_validation:
        run_on_main(load_validation, "Validation loader initialization",
                    distributed=world_size > 1, return_result=False)
    return train, validation


def _pretraining_dataset(corpus_dir, index_dir, context_length, split):
    corpus = IndexedTokenCorpus(corpus_dir / split)
    if split == "val" and corpus.num_tokens <= context_length:
        raise ValueError("Requested validation has no usable samples.")
    return GPTDataset(corpus, index_dir, context_length, prefix=split)


def build_dataloaders(corpus_dir, index_dir, model_config, train_config, num_workers=0,
                      use_validation=True, rank=0, world_size=1, pin_memory=False):
    """Build pretraining loaders for direct inspection and evaluation."""
    def dataset(split):
        return _pretraining_dataset(Path(corpus_dir), index_dir, model_config.context_length, split)

    return build_training_loaders(dataset, train_config, num_workers, rank, world_size, pin_memory, use_validation)


def run_training(raw_model, config, runtime, train, val, *, data_sha, tokenizer_sha, task, resume_path=None,
                 save_checkpoints=True, stop_after_step=None, formal_identity=None, on_ready=None):
    """Assemble the same training runtime for Base, Mid-training and SFT."""
    raw_model.to(runtime.device)
    if config.compile_model:
        raw_model.compile()
    model = wrap_data_parallel(raw_model, runtime)
    optimizers = build_optimizers(raw_model, config, adamw_only=task["stage"] != "base")
    trainer = Trainer(model, train, val, optimizers, config, data_sha, tokenizer_sha,
                      task_identity=task, formal_identity=formal_identity)
    if resume_path is not None:
        trainer.load_checkpoint(resume_path)

    if stop_after_step is not None and (
        not save_checkpoints or type(stop_after_step) is not int
        or not trainer.global_step < stop_after_step < config.max_steps
    ):
        raise ValueError("Invalid stop_after_step for this training session.")

    tokens_per_step = (config.micro_batch_size * config.gradient_accumulation_steps
                       * raw_model.config.context_length * runtime.world_size)
    if runtime.is_main:
        print(f"DP Size: {runtime.world_size} | Device: {runtime.device} | "
              f"Stage: {task['stage']} | Precision: {config.precision} | "
              f"Tokens per Step: {tokens_per_step} | Start Step: {trainer.global_step}", flush=True)
    if on_ready is not None:
        trainer.run_on_main(lambda: on_ready(_training_info(trainer, runtime, tokens_per_step)),
                            "Experiment setup")
    monitor = (
        TrainingMonitor(trainer, Path(config.checkpoint_dir) / "training_metrics.csv", resume=resume_path is not None)
        if save_checkpoints and config.log_csv else nullcontext()
    )
    with monitor as active:
        trainer.train(save_checkpoints=save_checkpoints, monitor=active, stop_after_step=stop_after_step)
    return trainer.global_step


def _training_info(trainer, runtime, tokens_per_step):
    model, config, dataset = trainer.raw_model, trainer.config, trainer.train_loader.dataset
    context = model.config.context_length
    parameters = list(model.parameters())
    device = runtime.device
    return dict(
        dataset_sha256=trainer.dataset_sha256, tokenizer_sha256=trainer.tokenizer_sha256,
        model_parameters=sum(p.numel() for p in parameters),
        trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
        training_samples=len(dataset), train_documents=dataset.corpus.num_documents,
        train_tokens=dataset.corpus.num_tokens, usable_train_tokens=len(dataset) * context,
        validation_enabled=trainer.val_loader is not None, dp_size=runtime.world_size,
        tokens_per_step=tokens_per_step,
        max_steps=config.max_steps, start_step=trainer.global_step, device=str(device),
        device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        backend=str(dist.get_backend()) if dist.is_initialized() else None,
        runtime_policy=deterministic_runtime_state(),
    )


def run_pretraining(
    model_config, train_config, corpus_dir, resume_path=None, num_workers=0,
    use_validation=True, save_checkpoints=True, on_ready=None, stop_after_step=None,
    formal_identity=None, *, scope="pilot",
):
    if type(num_workers) is not int or num_workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    if type(use_validation) is not bool or type(save_checkpoints) is not bool:
        raise ValueError("use_validation and save_checkpoints must be boolean.")
    task = base_task(scope)
    corpus_dir = Path(corpus_dir).resolve()
    index_dir = corpus_dir / "indices"
    context = model_config.context_length

    def dataset(split):
        return _pretraining_dataset(corpus_dir, index_dir, context, split)

    def tokenizer_identity():
        if train_config.tokenizer_path is None:
            return None  # Synthetic tests and benchmark datasets.
        data, fingerprint = ByteLevelBPETokenizer.read_file(train_config.tokenizer_path)
        vocab_size = len(data["ranks"]) + len(data["special_token_to_id"])
        if model_config.vocab_size != vocab_size:
            raise ValueError(f"模型 vocab_size={model_config.vocab_size} 与 Tokenizer vocab_size={vocab_size} 不一致。")
        return fingerprint

    runtime = initialize_parallel(train_config.device, deterministic=train_config.deterministic)
    try:
        distributed = runtime.world_size > 1
        if save_checkpoints:
            run_on_main(lambda: validate_training_output(train_config.checkpoint_dir, resume_path),
                        "Training output check", distributed=distributed)
        if not (corpus_dir / "_SUCCESS").is_file():
            raise ValueError(f"Incomplete dataset: {corpus_dir}")
        tokenizer_sha = run_on_main(tokenizer_identity, "Tokenizer verification", distributed=distributed)
        set_seed(train_config.seed)
        train, val = build_training_loaders(
            dataset, train_config, num_workers, runtime.rank, runtime.world_size,
            train_config.pin_memory and runtime.device.type == "cuda", use_validation,
        )
        data_sha = run_on_main(lambda: dataset_fingerprint(
            corpus_dir, include_validation=use_validation, tokenizer_sha256=tokenizer_sha, context_length=context,
        ), "Dataset fingerprint", distributed=distributed)
        return run_training(GPT(model_config), train_config, runtime, train, val, data_sha=data_sha,
                            tokenizer_sha=tokenizer_sha, task=task, resume_path=resume_path,
                            save_checkpoints=save_checkpoints,
                            on_ready=on_ready, stop_after_step=stop_after_step, formal_identity=formal_identity)
    finally:
        cleanup_parallel()
