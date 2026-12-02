"""EXP001 SFT 候选语料：固定身份下载、格式审计、确定性划分、离线编码。
准备、审查并按冻结计划启动训练。复用 Phase A 下载器和 Phase C Chat Template/Data Preparation。
"""
import argparse
from collections import Counter
from itertools import islice
from time import perf_counter
import hashlib
import json
from pathlib import Path
import random
import tempfile
import os
import shlex
import shutil
import sys
from datetime import datetime, timezone

import yaml

import numpy as np

from Experiment_Settings.formal_identity import check_topology, runtime_identity, source_identity
from Step04_training_pipeline.pipeline01_configure import TrainingConfig
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import configure_deterministic_runtime
from Step06_post_training.post01_conversation import normalize_messages
from Step06_post_training.post02_chat_template import TEMPLATE_VERSION, render_normalized_batch
from Step06_post_training.post03_sft_data import open_sft_writers, finalize_sft_data, sha256_file, verify_sft_data

REPO_ID = 'jingyaogong/minimind_dataset'
REVISION = 'a248e68061227acb720f57197569e2964c938d6e'
FILENAME = 'sft_mini_512.jsonl'
SOURCE = f'hf://datasets/{REPO_ID}@{REVISION}/{FILENAME}'  # 历史报告身份格式
RAW_SHA = '475039fa9b80ad365bc23d837b1a7695c7c680d950713a91359621fbb7607852'
SEED = 42
CONTEXT = 512
VAL_PER_MILLE = 5
WORLD_SIZE = 2
ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / 'Experiment_Settings/sft_configures/exp001_sft_formal_template.yaml' 


def split_for(identity, seed=SEED, val_per_mille=VAL_PER_MILLE):
    # 使用与 post03 一致的编码后对话身份，重复对话始终进入同一 split。
    bucket = int.from_bytes(hashlib.sha256(f'{seed}:'.encode() + identity).digest()[:8], 'big') % 1000
    return 'val' if bucket < val_per_mille else 'train'


def length_summary(histogram):
    count = sum(histogram.values())
    if not count:
        return {}
    result = {'min': min(histogram), 'max': max(histogram),
              'mean': sum(k*v for k, v in histogram.items()) / count}
    for p in (50, 90, 95, 99):
        cumulative = 0
        target = (count * p + 99) // 100
        for length, n in sorted(histogram.items()):
            cumulative += n
            if cumulative >= target:
                result[f'p{p}'] = length
                break
    return result


def prepare_candidate(raw, output, tokenizer, *, expected_raw_sha, context=CONTEXT,
                      seed=SEED, val_per_mille=VAL_PER_MILLE, encode_batch_size=1024, num_threads=8):
    """测试可注入小语料和 tokenizer；CLI 固定正式 EXP001 来源与参数。"""
    raw, output = Path(raw).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not 0 < val_per_mille < 1000 or context < 1:
        raise ValueError('Invalid split or context')
    if any(type(x) is not int or x < 1 for x in (encode_batch_size, num_threads)):
        raise ValueError('Positive integer encode batch size and thread count required')
    if sha256_file(raw) != expected_raw_sha:
        raise ValueError('Raw corpus SHA256 mismatch')
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, reasons = Counter(), Counter()
    stats = {name: Counter() for name in ('train', 'val')}
    lengths, kept_lengths, supervised_lengths = Counter(), Counter(), Counter()
    seen = set()
    samples = {name: [] for name in stats}
    rng = random.Random(seed)
    source_hash = hashlib.sha256()
    started = perf_counter()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.exp001-sft-') as tmp:
        root = Path(tmp) / 'candidate'
        root.mkdir()
        with (raw.open('rb') as source, (root/'train.jsonl').open('w', encoding='utf-8') as train,
              (root/'val.jsonl').open('w', encoding='utf-8') as val,
              open_sft_writers(root/'dataset', tokenizer, context) as writers,
              (root/'rejected.jsonl').open('w', encoding='utf-8') as rejected):
            targets = {'train': train, 'val': val}

            def reject(line_no, reason, detail=None):
                counts[reason] += 1
                row = {'line': line_no, 'reason': reason}
                if detail is not None:
                    row['detail'] = detail
                rejected.write(json.dumps(row, ensure_ascii=True) + '\n')

            lines = enumerate(source, 1)
            next_progress = 100000
            while batch := list(islice(lines, encode_batch_size)):
                events, conversations = [], []
                for line_no, line in batch:
                    source_hash.update(line)
                    counts['raw_lines'] += 1
                    if not line.strip():
                        events.append((line_no, 'blank', None, None))
                        continue
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict) or 'conversations' not in row:
                            raise ValueError('Missing conversations field')
                        messages = normalize_messages(row['conversations'])
                        serialized = json.dumps({'messages': messages}, ensure_ascii=False)
                        serialized.encode('utf-8')
                    except (ValueError, TypeError, UnicodeError) as exc:
                        reasons[type(exc).__name__ + ': ' + str(exc).split(': line ')[0][:120]] += 1
                        events.append((line_no, 'invalid', type(exc).__name__, None))
                        continue
                    events.append((line_no, None, messages, serialized))
                    conversations.append(messages)
                # tiktoken 批量多线程编码；每条消息只编码一次。
                encoded = iter(render_normalized_batch(tokenizer, conversations, num_threads=num_threads))
                # 主线程严格按输入顺序提交，保留首次出现的样本和原拒绝日志顺序。
                for line_no, reason, messages, serialized in events:
                    if reason is not None:
                        reject(line_no, reason, messages)
                        continue
                    ids, mask = next(encoded)
                    n, supervised = len(ids)-1, sum(mask[1:])
                    lengths[n] += 1
                    if n > context:
                        reject(line_no, 'too_long', n)
                        continue
                    identity = hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).digest()
                    if identity in seen:
                        reject(line_no, 'duplicate')
                        continue
                    seen.add(identity)
                    split = split_for(identity, seed, val_per_mille)
                    s = stats[split]
                    s['retained'] += 1
                    s['nonpadding_tokens'] += n
                    s['supervised_tokens'] += supervised
                    turns = sum(m['role']=='assistant' for m in messages)
                    s['single_turn' if turns == 1 else 'multi_turn'] += 1
                    if any('minimind' in m['content'].casefold() for m in messages if m['role']=='assistant'):
                        s['assistant_mentions_minimind'] += 1
                    kept_lengths[n] += 1
                    supervised_lengths[supervised] += 1
                    targets[split].write(serialized+'\n')
                    writers[split].append(ids, mask)
                    # 固定种子 reservoir sample，每个 split 最多 10 条完整对话供人工审阅。
                    sample = {'line': line_no, 'encoded_sha256': identity.hex(), 'positions': n,
                              'supervised_tokens': supervised, 'turns': turns}
                    sample['messages'] = messages
                    sample_list = samples[split]
                    if len(sample_list) < 10:
                        sample_list.append(sample)
                    else:
                        index = rng.randrange(s['retained'])
                        if index < 10:
                            sample_list[index] = sample
                    counts['retained'] += 1
                if counts['raw_lines'] >= next_progress:
                    elapsed = perf_counter() - started
                    print(f'Audit/encode: {counts["raw_lines"]} lines, retained={counts["retained"]}, '
                          f'{counts["raw_lines"]/max(elapsed, 1e-9):.0f} lines/s', flush=True)
                    next_progress = (counts['raw_lines']//100000 + 1)*100000
        if source_hash.hexdigest() != expected_raw_sha:
            raise ValueError('Raw corpus changed during audit')
        if not all(s['retained'] for s in stats.values()):
            raise ValueError('Empty train/val after audit')
        del seen
        manifest = finalize_sft_data(root/'dataset', tokenizer, context, writers,
                                     {name: sha256_file(root/f'{name}.jsonl') for name in stats})
        data_sha = verify_sft_data(root/'dataset', tokenizer.fingerprint, context)
        for name, s in stats.items():
            m = manifest['splits'][name]
            if (m['retained'], m['tokens']-m['retained'], m['supervised_tokens']) != (
                    s['retained'], s['nonpadding_tokens'], s['supervised_tokens']) or m['too_long'] or m['duplicates']:
                raise ValueError(f'Audit/encoded dataset mismatch: {name}')
            s['compute_tokens_per_pass'] = s['retained'] * context
            s['padding_ratio'] = m['padding_ratio']
            s['supervised_ratio'] = m['supervised_ratio']
        report = {'status': 'SFT_DATA_CANDIDATE_READY_REVIEW_PENDING', 'formal_training_authorized': False,
                  'source': SOURCE, 'raw_path': str(raw), 'raw_sha256': expected_raw_sha,
                  'tokenizer_sha256': tokenizer.fingerprint, 'template_version': TEMPLATE_VERSION,
                  'context_length': context, 'split_policy': 'sha256_seed_encoded_identity_mod1000_v1',
                  'seed': seed, 'val_per_mille': val_per_mille, 'counts': dict(counts),
                  'invalid_reason_counts': dict(reasons), 'splits': {k: dict(v) for k,v in stats.items()},
                  'lengths_all_valid': length_summary(lengths), 'lengths_retained': length_summary(kept_lengths),
                  'supervised_lengths_retained': length_summary(supervised_lengths),
                  'manual_review_samples': {k: [{x:y for x,y in row.items() if x != 'messages'} for row in v] for k,v in samples.items()},
                  'dataset_sha256': data_sha,
                  'encoding': {'mode': 'single_pass_ordered_batch_v1', 'batch_size': encode_batch_size,
                               'num_threads': num_threads},
                  'pending': ['operator: B09 human review, corpus sample and license review'],
                  'scope_limits': ['exact encoded conversation dedup only',
                                   'no exhaustive pretraining/benchmark or near-duplicate scan',
                                   'source model identity answers are not rewritten']}
        with (root/'review_samples.jsonl').open('w', encoding='utf-8') as f:
            for split, rows in samples.items():
                for row in rows:
                    f.write(json.dumps({'split': split, **row}, ensure_ascii=False) + '\n')
        report['review_samples_sha256'] = sha256_file(root/'review_samples.jsonl')
        (root/'audit_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    return report



def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def verified_data(output, tokenizer_sha256):
    """复用已完成的数据，重新校验实际文件而非只相信 _SUCCESS。"""
    output = Path(output).resolve()
    report = read_json(output/'audit_report.json')
    identity = (report['source'], report['raw_sha256'], report['tokenizer_sha256'],
                report['context_length'], report['template_version'], report['seed'], report['val_per_mille'])
    if identity != (SOURCE, RAW_SHA, tokenizer_sha256, CONTEXT, TEMPLATE_VERSION, SEED, VAL_PER_MILLE):
        raise ValueError('Formal corpus audit identity mismatch')
    digest = verify_sft_data(output/'dataset', tokenizer_sha256, CONTEXT)
    if digest != report['dataset_sha256'] or sha256_file(output/'review_samples.jsonl') != report['review_samples_sha256']:
        raise ValueError('Prepared corpus identity mismatch')
    manifest = read_json(output/'dataset/manifest.json')
    for split in ('train','val'):
        m, r = manifest['splits'][split], report['splits'][split]
        if (m['retained'], m['supervised_tokens'], m['tokens']-m['retained']) != (r['retained'], r['supervised_tokens'], r['nonpadding_tokens']):
            raise ValueError('Corpus audit/manifest counts differ')
    return report


def budget_for(train_samples, supervised_tokens, micro_batch_size=16, accumulation=2):
    if any(type(x) is not int or x <= 0 for x in (train_samples, supervised_tokens, micro_batch_size, accumulation)):
        raise ValueError('Positive integer training counts required')
    batch = WORLD_SIZE * micro_batch_size * accumulation
    steps = (train_samples + batch - 1) // batch
    extra = steps * batch - train_samples
    return {'epochs_target': 1, 'train_samples': train_samples, 'global_batch_size': batch,
            'max_steps': steps, 'sample_visits': steps*batch, 'cyclic_wrap_samples': extra,
            'compute_positions': steps*batch*CONTEXT, 'supervised_tokens_one_pass': supervised_tokens,
            'supervised_tokens_upper_bound': supervised_tokens+extra*CONTEXT,
            'first_stop_step': min(20, steps)}


def check_parent(base, tokenizer_path):
    from Step01_tokenizer.tokenizer02_tokenizer import ByteLevelBPETokenizer
    from Step04_training_pipeline.pipeline05_checkpoint import read_parent_checkpoint
    from Step03_model.model00_configure.model00_config import BaseModelConfig
    tokenizer = ByteLevelBPETokenizer.load(tokenizer_path)
    if len(tokenizer.vocab) != 6400:
        raise ValueError('EXP001 frozen Tokenizer identity mismatch')
    parent, digest = read_parent_checkpoint(base, tokenizer.fingerprint, parent_stage="base", scope="formal")
    m = BaseModelConfig(**parent['model_config'])
    if (m.vocab_size, m.context_length, m.d_model, m.n_layers, m.n_heads, m.n_kv_heads, m.d_ff, m.mlp_type) != (6400,512,768,16,8,2,2048,'swiglu'):
        raise ValueError('EXP001 frozen Base Checkpoint identity/config mismatch')
    return tokenizer, (digest, parent["global_step"])


def disjoint(a, b):
    return not (a == b or a.is_relative_to(b) or b.is_relative_to(a))


def disk_free(path):
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def make_plan(output, run_dir, base, tokenizer, report, *, base_identity, micro_batch_size=16, accumulation=2):
    """生成完整可运行 YAML；数据和模型输出分开。"""
    output, run_dir, base, tokenizer = (Path(p).resolve() for p in (output, run_dir, base, tokenizer))
    if run_dir.exists():
        raise FileExistsError(f'New run directory required: {run_dir}')
    if not all(disjoint(run_dir, p) for p in (output, base.parent, tokenizer)):
        raise ValueError('Run directory must be separate from data and frozen Base assets')
    budget = budget_for(report['splits']['train']['retained'], report['splits']['train']['supervised_tokens'], micro_batch_size, accumulation)
    fields = yaml.safe_load(POLICY.read_text(encoding='utf-8'))
    fields.update(tokenizer_path=str(tokenizer), checkpoint_dir=str(run_dir/'checkpoints'),
                  micro_batch_size=micro_batch_size, gradient_accumulation_steps=accumulation,
                  max_steps=budget['max_steps'], warmup_steps=min(budget['max_steps']-1, int(budget['max_steps']*0.03)))
    TrainingConfig(**{**fields, 'betas':tuple(fields['betas'])})
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run_dir.parent, prefix='.sft-plan-') as tmp:
        stage = Path(tmp)/'plan'; stage.mkdir()
        config = stage/'formal_sft.yaml'
        config.write_text(yaml.safe_dump(fields, sort_keys=False), encoding='utf-8')
        plan = {'status':'C08_DATA_AND_CONFIG_READY_REVIEW_PENDING', 'formal_training_authorized':False,
                'experiment':'EXP001-SFT', 'base_checkpoint':str(base), 'base_checkpoint_sha256':base_identity[0],
                'base_step':base_identity[1], 'tokenizer':str(tokenizer), 'tokenizer_sha256':report['tokenizer_sha256'],
                'data_root':str(output), 'dataset':str(output/'dataset'), 'dataset_sha256':report['dataset_sha256'],
                'audit_report_sha256':sha256_file(output/'audit_report.json'),
                'config':str(run_dir/'formal_sft.yaml'), 'config_sha256':sha256_file(config),
                'source_identity':source_identity(), 'world_size':WORLD_SIZE, 'num_workers':0,
                'budget':budget}
        write_json(stage/'training_plan.json', plan)
        if run_dir.exists():
            raise FileExistsError(run_dir)
        stage.rename(run_dir)
    return plan


def training_commands(plan):
    run_dir = Path(plan['config']).parent
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
    device_env = ['-u', 'CUDA_VISIBLE_DEVICES'] if visible_devices is None else [f'CUDA_VISIBLE_DEVICES={visible_devices}']
    base = ['env', *device_env, 'TRITON_DEFAULT_FP_FUSION=1', sys.executable, '-m', 'torch.distributed.run',
            '--standalone', f'--nproc-per-node={plan["world_size"]}', '-m',
            'Workflows.Phase_C_SFT.workflow02_prepare_formal_sft', 'train', '--run-dir', str(run_dir)]
    stop = plan['budget']['first_stop_step']
    resume = run_dir/'checkpoints'/f'checkpoint_step_{stop}.pt'
    return {'start': shlex.join(base),
            'resume': shlex.join([*base, '--resume', str(resume)]) if stop < plan['budget']['max_steps'] else None}


def check_plan(run_dir, reviewed):
    """只验证/记录人工确认，不启动训练。"""
    import torch
    run_dir = Path(run_dir).resolve()
    plan_bytes = (run_dir/'training_plan.json').read_bytes()
    plan = json.loads(plan_bytes)
    report = verified_data(plan['data_root'], plan['tokenizer_sha256'])
    config = run_dir/'formal_sft.yaml'
    if (plan['world_size'], plan['num_workers']) != (WORLD_SIZE, 0):
        raise ValueError('Unexpected EXP001 plan runtime')
    if (sha256_file(plan['base_checkpoint']) != plan['base_checkpoint_sha256']
        or sha256_file(plan['tokenizer']) != plan['tokenizer_sha256']
        or report['dataset_sha256'] != plan['dataset_sha256'] or sha256_file(Path(plan['data_root'])/'audit_report.json') != plan['audit_report_sha256']
        or str(config) != plan['config'] or str(Path(plan['data_root'])/'dataset') != plan['dataset']
        or sha256_file(config) != plan['config_sha256'] or source_identity() != plan.get('source_identity')):
        raise ValueError('Frozen plan/source/asset identity changed')
    fields = yaml.safe_load(config.read_text(encoding='utf-8'))
    cfg = TrainingConfig(**{**fields,'betas':tuple(fields['betas'])})
    expected_budget = budget_for(report['splits']['train']['retained'],report['splits']['train']['supervised_tokens'],cfg.micro_batch_size,cfg.gradient_accumulation_steps)
    if (plan['budget'] != expected_budget or cfg.max_steps != expected_budget['max_steps']
        or cfg.tokenizer_path != plan['tokenizer'] or Path(cfg.checkpoint_dir) != run_dir/'checkpoints'
        or not disjoint(run_dir, Path(plan['base_checkpoint']).parent) or not disjoint(run_dir, Path(plan['data_root']))):
        raise ValueError('Training plan/config budget or paths mismatch')
    if Path(cfg.checkpoint_dir).exists() and any(Path(cfg.checkpoint_dir).iterdir()):
        raise FileExistsError('Training has already produced output; use original resume command, not new preflight')
    if disk_free(run_dir) < 8 * 1024**3:
        raise RuntimeError('Need at least 8 GiB free for SFT checkpoints')
    if not torch.cuda.is_available() or torch.cuda.device_count() != WORLD_SIZE or not torch.distributed.is_nccl_available():
        raise RuntimeError('Require exactly two visible CUDA GPUs and NCCL')
    if os.environ.get('TRITON_DEFAULT_FP_FUSION') != '1':
        raise RuntimeError('Set TRITON_DEFAULT_FP_FUSION=1 for the recorded training environment')
    gpus = []
    for index in range(WORLD_SIZE):
        with torch.cuda.device(index):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError(f'GPU {index} lacks native BF16')
            free,total = torch.cuda.mem_get_info()
            if free < 8*1024**3:
                raise RuntimeError(f'GPU {index}: less than 8 GiB free; actual batch fit still needs first steps')
            gpus.append({'name':torch.cuda.get_device_name(index),'free_bytes':free,'total_bytes':total})
    result = {'status':'C08_READY_FOR_FIRST20' if reviewed else 'C08_REVIEW_PENDING',
              'formal_training_authorized':bool(reviewed), 'checked_utc':datetime.now(timezone.utc).isoformat(),
              'training_plan_sha256':hashlib.sha256(plan_bytes).hexdigest(),
              'operator_confirmed_b09_quality_corpus_license_and_samples':bool(reviewed),
              'runtime_identity':runtime_identity(WORLD_SIZE), 'gpu_memory':gpus,
              'budget':plan['budget'], 'commands':training_commands(plan) if reviewed else None,
              'scope':'Preflight only; actual batch fit, convergence and model quality not yet validated.'}
    temp = run_dir/'readiness.json.tmp'; write_json(temp,result); temp.replace(run_dir/'readiness.json')
    return result


def run_formal_training(run_dir, resume=None):
    from Step06_post_training.post06_sft_train import run_post_training

    run_dir = Path(run_dir).resolve()
    receipt_path = run_dir/'readiness.json'
    if not receipt_path.is_file():
        raise ValueError('Formal SFT requires readiness.json from check --reviewed.')
    receipt_bytes = receipt_path.read_bytes()
    receipt = json.loads(receipt_bytes)
    plan_bytes = (run_dir/'training_plan.json').read_bytes()
    if (receipt.get('status') != 'C08_READY_FOR_FIRST20'
            or receipt.get('formal_training_authorized') is not True
            or receipt.get('training_plan_sha256') != hashlib.sha256(plan_bytes).hexdigest()):
        raise ValueError('Formal SFT requires an approved receipt for this exact training plan.')
    plan = json.loads(plan_bytes)
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    if world_size != plan['world_size']:
        raise ValueError('Formal SFT world size differs from the accepted plan.')
    check_topology(world_size)
    source = source_identity()
    if source != plan.get('source_identity'):
        raise ValueError('Running source or uv.lock differs from the SFT plan.')
    config_bytes = (run_dir/'formal_sft.yaml').read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != plan['config_sha256']:
        raise ValueError('Formal SFT config differs from the accepted plan.')
    if sha256_file(Path(plan['data_root'])/'audit_report.json') != plan['audit_report_sha256']:
        raise ValueError('Formal SFT audit report differs from the accepted plan.')

    fields = yaml.safe_load(config_bytes)
    config = TrainingConfig(**{**fields, 'betas': tuple(fields['betas'])})
    configure_deterministic_runtime(config.deterministic)
    runtime = runtime_identity(world_size)
    if runtime != receipt.get('runtime_identity'):
        raise ValueError('Running environment differs from SFT readiness.')

    budget = plan['budget']
    stop = budget['first_stop_step']
    if resume is not None or stop == budget['max_steps']:
        stop = None
    assets = {key: plan[key] for key in ('base_checkpoint_sha256', 'tokenizer_sha256', 'dataset_sha256')}
    formal_identity = dict(readiness_sha256=hashlib.sha256(receipt_bytes).hexdigest(),
                           **source, runtime=runtime, assets=assets)
    return run_post_training(
        plan['base_checkpoint'], plan['dataset'], config, stage="sft", parent_stage="base", scope="formal",
        parent_sha256=plan['base_checkpoint_sha256'], parent_steps=plan['base_step'],
        dataset_sha256=plan['dataset_sha256'], resume_path=resume, num_workers=plan['num_workers'],
        stop_after_step=stop, formal_identity=formal_identity,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='Download/prepare data and write full training YAML; never launch training')
    for name in ('base-checkpoint','tokenizer','storage-dir','output','run-dir'):
        prep.add_argument(f'--{name}', required=True, type=Path)
    prep.add_argument('--raw-file', type=Path, help='Existing raw file; frozen SHA256 still required')
    prep.add_argument('--reuse-prepared', action='store_true', help='Verify and reuse existing immutable dataset, write a new run plan')
    prep.add_argument('--encode-batch-size', type=int, default=1024)
    prep.add_argument('--num-threads', type=int, default=8)
    prep.add_argument('--micro-batch-size', type=int, default=16)
    prep.add_argument('--accumulation', type=int, default=2)
    check = sub.add_parser('check', help='Verify plan, assets, CUDA and optional human approval; do not launch')
    check.add_argument('--run-dir', required=True, type=Path)
    check.add_argument('--reviewed', action='store_true', help='Explicit operator approval: B09 quality, corpus license and sampled content reviewed')
    train = sub.add_parser('train', help='Train under the approved SFT plan')
    train.add_argument('--run-dir', required=True, type=Path)
    train.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if args.command == 'train':
        run_formal_training(args.run_dir, args.resume)
        return
    if args.command == 'check':
        print(json.dumps(check_plan(args.run_dir,args.reviewed), indent=2, ensure_ascii=False))
        return
    output, run_dir = args.output.resolve(), args.run_dir.resolve()
    if (run_dir.exists() or not disjoint(run_dir,output)
        or not disjoint(run_dir,args.base_checkpoint.resolve().parent)
        or not disjoint(output,args.base_checkpoint.resolve().parent)
        or not disjoint(output,args.tokenizer.resolve())
        or not disjoint(output,args.storage_dir.resolve())):
        raise ValueError('Use a new, separate run directory')
    if args.encode_batch_size < 1 or args.num_threads < 1:
        raise ValueError('Positive encode batch size and thread count required')
    if args.micro_batch_size < 1 or args.accumulation < 1:
        raise ValueError('Positive micro-batch and accumulation required')
    tokenizer, base_identity = check_parent(args.base_checkpoint, args.tokenizer)
    if args.reuse_prepared:
        if args.raw_file is not None:
            raise ValueError('--reuse-prepared and --raw-file are mutually exclusive')
        report = verified_data(output, tokenizer.fingerprint)
    else:
        if output.exists():
            raise FileExistsError(f'{output}; use --reuse-prepared only for verified complete data')
        if disk_free(output) < 8*1024**3 or (args.raw_file is None and disk_free(args.storage_dir) < 2*1024**3):
            raise RuntimeError('Insufficient space for SFT preparation')
        if args.raw_file is None:
            from Step00_corpus.corpus01_sources import download_corpus
            raw = download_corpus(REPO_ID, REVISION, {FILENAME: RAW_SHA}, args.storage_dir)[FILENAME][0]
        else:
            raw = args.raw_file
        report = prepare_candidate(raw,output,tokenizer,expected_raw_sha=RAW_SHA,
                                   encode_batch_size=args.encode_batch_size, num_threads=args.num_threads)
    plan = make_plan(output,run_dir,args.base_checkpoint,args.tokenizer,report,
                     base_identity=base_identity, micro_batch_size=args.micro_batch_size, accumulation=args.accumulation)
    print(json.dumps({'status':plan['status'],'counts':report['counts'],'splits':report['splits'],
                      'budget':plan['budget'],'report':str(output/'audit_report.json'),
                      'review_samples':str(output/'review_samples.jsonl'),'config':plan['config'],
                      'next':shlex.join(['uv','run','--no-sync','python','-m','Workflows.Phase_C_SFT.workflow02_prepare_formal_sft','check','--run-dir',str(run_dir)])},indent=2))


if __name__ == '__main__':
    main()
