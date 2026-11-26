"""正式训练前置检查：不启动训练，不代替真实多卡验收。"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from Experiment_Settings.config_loader.config_loader import load_experiment, resolve_training_config
from Step03_model.model03_GPT_model.gpt_model import GPT
from Step04_training_pipeline.pipeline05_checkpoint import tokenizer_fingerprint, dataset_fingerprint
from Step04_training_pipeline.pipeline09_parallelism.parallel03_data_parallel import require_ddp
from Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment import main as check_environment
from .workflow05_prepare_experiment_data import file_identity


def check_plan(config_path, world_size, *, output_root=None, source_path_mapper=None):
    settings = load_experiment(config_path)
    model, training, parallel, budget = resolve_training_config(settings, world_size, mode='formal')
    require_ddp(parallel)
    data = settings.get('data', {})
    if not data.get('corpus_dir') or not data.get('tokenizer_path'):
        raise ValueError('Use a prepared experiment configuration.')
    corpus = Path(data['corpus_dir']).resolve()
    tokenizer = Path(data['tokenizer_path']).resolve()
    prepared = corpus.parent
    if not (prepared/'_SUCCESS').is_file() or not (corpus/'_SUCCESS').is_file():
        raise ValueError('Preparation and dataset must both be complete.')
    stats = json.loads((prepared/'dataset_stats.json').read_text(encoding='utf-8'))
    audit = json.loads((prepared/'corpus_audit.json').read_text(encoding='utf-8'))
    sources = json.loads((prepared/'source_manifest.json').read_text(encoding='utf-8'))
    if sources['mutable_hf_urls'] or audit['train_val_overlap'] or audit['train_benchmark_overlap']:
        raise ValueError('Resolve mutable HF revisions or exact contamination before formal training.')
    if not audit['benchmark_checked'] or not audit['splits']['benchmark']['documents']:
        raise ValueError('Provide independent benchmark documents for the exact-overlap audit.')
    # 迁移后仅重绑实际读取位置，原始 source_manifest 字节保持不变。
    for item in sources['files']:
        path = source_path_mapper(item['path']) if source_path_mapper else item['path']
        actual = file_identity(path)
        expected = {**item, 'path': str(Path(path).resolve())} if source_path_mapper else item
        if actual != expected:
            raise ValueError('Source identity differs from preparation manifest.')
    digest = tokenizer_fingerprint(tokenizer)
    if len(json.loads(tokenizer.read_text(encoding='utf-8'))['vocab']) != model.vocab_size:
        raise ValueError('Tokenizer vocabulary mismatch.')
    for split in ('train','val') if data.get('use_validation', True) else ('train',):
        meta = json.loads((corpus/f'{split}.meta.json').read_text(encoding='utf-8'))
        index = json.loads((corpus/'indices'/f'{split}_index_meta.json').read_text(encoding='utf-8'))
        if meta['tokenizer_sha256'] != digest or index['context_length'] != model.context_length:
            raise ValueError(f'{split}: tokenizer or context mismatch.')
    include_validation = bool(data.get('use_validation', True) and stats['val']['samples'])
    if stats['fingerprint_includes_validation'] != include_validation or stats['tokenizer_sha256'] != digest or stats['dataset_sha256'] != dataset_fingerprint(corpus, include_validation=include_validation):
        raise ValueError('Prepared artifact fingerprint mismatch.')
    with torch.device('meta'):
        gpt = GPT(model)
    params = sum(p.numel() for p in gpt.parameters())
    keep = training.keep_last_n_checkpoints
    count = (budget['max_steps'] + training.checkpoint_interval - 1)//training.checkpoint_interval
    peak = min(count, keep + 1) if keep is not None else count
    # 粗略按三份 FP32 参数估计；额外预留空间仍需实测。
    estimate = params * 12 * peak
    root = Path(output_root or settings.get('output',{}).get('root_dir','outputs/experiments')).resolve()
    while not root.exists():
        root = root.parent
    free = shutil.disk_usage(root).free
    return dict(budget=budget, model_parameters=params, usable_train_tokens=stats['train']['usable_tokens'],
                effective_epochs=budget['planned_tokens']/stats['train']['usable_tokens'],
                checkpoint_peak_estimate_bytes=estimate, disk_free_bytes=free,
                disk_estimate_ok=free >= estimate, tokenizer_sha256=digest,
                benchmark_audit_scope=audit['scope'])


def check_devices(world_size, require_compile=False, require_bf16=True):
    available = torch.cuda.device_count()
    devices = []
    for i in range(min(world_size, available)):
        with torch.cuda.device(i):
            props = torch.cuda.get_device_properties(i)
            devices.append(dict(name=props.name, memory_bytes=props.total_memory,
                                native_bf16=torch.cuda.is_bf16_supported(including_emulation=False)))
    triton = None
    if require_compile:
        from torch.utils._triton import has_triton
        triton = bool(has_triton())
    nccl = torch.distributed.is_nccl_available()
    return dict(cuda_available=torch.cuda.is_available(), visible_devices=available, devices=devices,
                nccl_available=nccl, triton_available=triton,
                ok=bool(available >= world_size and nccl and (not require_bf16 or all(d['native_bf16'] for d in devices))
                and (not require_compile or triton)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--world-size', type=int, default=4)
    parser.add_argument('--output-root')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--require-compile', action='store_true')
    args = parser.parse_args(argv)
    plan = check_plan(args.config, args.world_size, output_root=args.output_root)
    print(json.dumps(plan, indent=2))
    if args.plan_only:
        return 0 if plan['disk_estimate_ok'] else 1
    env_ok = check_environment(5) == 0
    settings = load_experiment(args.config)
    devices = check_devices(args.world_size, args.require_compile or settings['training'].get('compile_model',False),
                            require_bf16=settings['training'].get('precision','fp32') == 'bf16')
    print(json.dumps(devices, indent=2))
    print('Preflight only. Actual NCCL, resume, compile and throughput tests remain required.')
    return 0 if env_ok and devices['ok'] and plan['disk_estimate_ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
