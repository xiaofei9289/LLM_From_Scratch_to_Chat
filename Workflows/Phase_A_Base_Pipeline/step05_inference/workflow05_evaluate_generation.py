"""Step05.8：比较四个真实 Checkpoint 的生成质量，不重新训练。"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[3]
TOKENIZER = ROOT / 'outputs/verification/step01/tokenizer.json'
DATASET = ROOT / 'outputs/verification/step02/v002'
CHECKPOINTS = ROOT / 'outputs/verification/step04/v002'
OUTPUT_ROOT = ROOT / 'outputs/verification/step05/generation_quality'
TOKENIZER_SHA = 'cf0c11bcced4df684f3cf58d63f6b8327ce600bb078a3d31ae15376d79ee6e6e'
STEPS = (50, 100, 150, 200)
PROMPTS = (
    ('story', 'Once upon a time'),
    ('encyclopedic', 'The history of the city'),
    ('science', 'The earth is'),
    ('biography', 'He was born in'),
    ('sports', 'The team won the'),
    ('narrative', 'In the following year'),
)
# 同一设备上固定采样参数；两组 Seed 可观察单次随机采样的局限。
SETTINGS = (
    ('greedy', True, 1.0, None, 42),
    ('topk20_seed42', False, 0.8, 20, 42),
    ('topk20_seed43', False, 0.8, 20, 43),
    ('topk50_seed42', False, 1.0, 50, 42),
)
MAX_NEW_TOKENS = 64


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(name, ok):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        raise ValueError(f'Verification failed: {name}')


def token_metrics(ids):
    """重复率仅作诊断，不是语言质量的充分指标。"""
    bigrams = list(zip(ids, ids[1:]))
    distinct_1 = len(set(ids)) / len(ids) if ids else 0.0
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    adjacent_repeat = (sum(a == b for a, b in bigrams) / len(bigrams)
                       if bigrams else 0.0)
    return dict(distinct_1=distinct_1, distinct_2=distinct_2,
                adjacent_repeat=adjacent_repeat)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(device_name, version, checkpoint_dir=CHECKPOINTS, tokenizer_path=TOKENIZER, dataset_dir=None):
    legacy_dataset = dataset_dir is None
    dataset_dir = DATASET if legacy_dataset else dataset_dir
    from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
    from Step02_data.data05_get_dataset import GPTDataset
    from Step02_data.data06_data_loader import build_dataloader
    from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
    from Step04_training_pipeline.pipeline06_evaluator import evaluate
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step05_inference_pipeline.inference04_engine import InferenceEngine
    from Step05_inference_pipeline.inference03_generator import (
        _prepare_prompt, generate_token_ids,
    )

    start = perf_counter()
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if device_name == 'auto' else device_name
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if device == 'cpu':
        torch.set_num_threads(1)
    output = OUTPUT_ROOT / f'v{version:03d}'
    paths = [checkpoint_dir / f'checkpoint_step_{step}.pt' for step in STEPS]
    history_path = checkpoint_dir / 'validation.csv'
    print('=== Step05 - Generation Quality Evaluation ===')
    print(f'Checkpoint directory: {checkpoint_dir}\nTokenizer: {tokenizer_path}\nDataset: {dataset_dir}')
    print(f'Device: {device} | PyTorch: {torch.__version__} | Output: {output}')
    print(f'Prompts: {len(PROMPTS)} | Sampling settings: {len(SETTINGS)} | New tokens: {MAX_NEW_TOKENS}')

    # 1. 确认上游产物与 Step04 验收时一致。
    tok_hash = fingerprint(tokenizer_path)
    check('Accepted tokenizer identity', tok_hash == TOKENIZER_SHA)
    check('Published dataset and all required checkpoint/history files exist',
          (dataset_dir / '_SUCCESS').is_file() and all(p.is_file() for p in [*paths, history_path]))
    before = {p: fingerprint(p) for p in [tokenizer_path, *paths, history_path]}
    data_hash = dataset_fingerprint(dataset_dir, include_validation=True)
    # 旧默认仍要求历史固定指纹；显式路径要求所有四个权重绑定同一数据及词表。
    metadata = [json.loads((dataset_dir / f'{split}.meta.json').read_text(encoding='utf-8'))
                for split in ('train', 'val')]
    identities_ok = all(m.get('tokenizer_sha256') == tok_hash for m in metadata)
    for step, path in zip(STEPS, paths):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        identities_ok &= (saved.get('dataset_sha256') == data_hash
                          and saved.get('tokenizer_sha256') == tok_hash
                          and saved.get('global_step') == step)
        del saved
    check('Accepted dataset fingerprint', identities_ok and (not legacy_dataset or
          data_hash == 'acba9e802989bcff94dae0053dee810f3b5efb19715a6055c033b44619f7aaf1'))
    with history_path.open(encoding='utf-8-sig', newline='') as file:
        history = {int(r['step']): r for r in csv.DictReader(file)}
    check('Complete finite Step04 validation history',
          set(history) == {0, *STEPS} and all(
              math.isfinite(float(r[k])) for r in history.values() for k in ('val_loss', 'perplexity')))

    # 2. 所有模型使用相同的完整 Validation Dataset（146 个 Sample）。
    val_dataset = GPTDataset(IndexedTokenCorpus(dataset_dir / 'val'), dataset_dir / 'indices', 128, prefix='val')
    val_loader = build_dataloader(val_dataset, batch_size=4, num_workers=0, drop_last=False)
    check('Accepted complete validation dataset', len(val_dataset) == 146)
    # 防止覆盖历史评估。失败时保留该次目录供排查。
    output.mkdir(parents=True, exist_ok=False)
    validation = [dict(step=0, val_loss=float(history[0]['val_loss']),
                       perplexity=float(history[0]['perplexity']), source='step04_recorded_baseline')]
    rows = []
    loaded_ok = True
    metrics_ok = True
    generated_ok = True

    # 3. 每个 Checkpoint 加载一次；复用同一模型做定量评估与生成。
    for step, path in zip(STEPS, paths):
        engine = InferenceEngine(InferenceConfig(checkpoint_path=str(path), tokenizer_path=str(tokenizer_path),
                                                device=device, stop_at_eos=False))
        saved = torch.load(path, map_location='cpu', weights_only=True)
        loaded_ok &= (engine.checkpoint_step == step == saved['global_step']
                      and saved['dataset_sha256'] == data_hash
                      and saved['tokenizer_sha256'] == engine.tokenizer.fingerprint == tok_hash
                      and engine.model.config.context_length == 128
                      and engine.model.config.vocab_size == 1024
                      and not engine.model.training)
        metrics = evaluate(engine.model, val_loader, device)
        # CPU / CUDA 的浮点误差允许小容差；不是要求逐元素相等。
        metrics_ok &= (all(math.isfinite(v) for v in metrics.values())
                       and math.isclose(metrics['val_loss'], float(history[step]['val_loss']), rel_tol=1e-5, abs_tol=1e-5)
                       and math.isclose(metrics['perplexity'], float(history[step]['perplexity']), rel_tol=1e-4, abs_tol=1e-4))
        validation.append(dict(step=step, **metrics, source='reevaluated'))
        print(f"\nStep {step} | Val Loss: {metrics['val_loss']:.6f} | PPL: {metrics['perplexity']:.6f}")
        for category, prompt in PROMPTS:
            # 复用文本生成入口的 Prompt / 特殊 Token 策略，不重写生成循环。
            prompt_ids, _, forbidden, eos = _prepare_prompt(engine.tokenizer, prompt, False)
            for name, greedy, temperature, top_k, seed in SETTINGS:
                full_ids, new_ids = generate_token_ids(
                    engine.model, prompt_ids, max_new_tokens=MAX_NEW_TOKENS,
                    greedy=greedy, temperature=temperature, top_k=top_k,
                    forbidden_token_ids=forbidden, eos_token_id=eos, seed=seed,
                    use_kv_cache=True,
                )
                text = engine.tokenizer.decode(new_ids)
                generated_ok &= (len(new_ids) == MAX_NEW_TOKENS and full_ids == prompt_ids + new_ids
                                 and all(0 <= i < 1024 and i not in forbidden for i in new_ids))
                rows.append(dict(step=step, category=category, prompt=prompt, sampling=name,
                                 greedy=greedy, temperature=temperature, top_k=top_k, seed=seed,
                                 prompt_tokens=len(prompt_ids), new_tokens=len(new_ids),
                                 **token_metrics(new_ids), continuation=text,
                                 token_ids=json.dumps(new_ids)))
                # repr 保留空格、换行和不可见字符，方便终端诊断。
                print(f'  {category:12} | {name:15} | {text!r}')
        del engine, saved

    # 4. 验收的是评估流程正确性，不以生成文本的好坏作为 PASS 条件。
    check('All four models loaded with accepted checkpoint identities', loaded_ok)
    check('Reevaluated finite validation metrics match Step04 history', metrics_ok)
    expected = len(STEPS) * len(PROMPTS) * len(SETTINGS)
    keys = {(r['step'], r['category'], r['sampling']) for r in rows}
    check('Complete generation matrix and valid generated token IDs', generated_ok and len(rows) == len(keys) == expected)

    # 5. 保存逐条结果、验证指标和分组诊断，便于人工横向比较。
    summary = []
    for step in STEPS:
        for name, *_ in SETTINGS:
            group = [r for r in rows if r['step'] == step and r['sampling'] == name]
            summary.append(dict(step=step, sampling=name, samples=len(group), **{
                key: sum(r[key] for r in group) / len(group)
                for key in ('distinct_1', 'distinct_2', 'adjacent_repeat')}))
    write_csv(output / 'validation.csv', validation)
    write_csv(output / 'generation.csv', rows)
    write_csv(output / 'generation_summary.csv', summary)
    with (output / 'generation.txt').open('w', encoding='utf-8') as file:
        file.write(f'Device: {device}; max_new_tokens: {MAX_NEW_TOKENS}; checkpoint directory: {checkpoint_dir}; dataset: {dataset_dir}; tokenizer: {tokenizer_path}\n')
        for category, prompt in PROMPTS:
            file.write(f'\n{"=" * 72}\n{category}: {prompt!r}\n')
            for name, *_ in SETTINGS:
                file.write(f'\n--- {name} ---\n')
                for r in rows:
                    if r['category'] == category and r['sampling'] == name:
                        file.write(f"Step {r['step']:3}: {r['continuation']!r}\n")
    check('All evaluation reports written', all((output / name).stat().st_size > 0 for name in
          ('validation.csv', 'generation.csv', 'generation_summary.csv', 'generation.txt')))
    check('Original tokenizer, dataset, checkpoints and history unchanged',
          all(fingerprint(p) == h for p, h in before.items())
          and dataset_fingerprint(dataset_dir, include_validation=True) == data_hash)
    print(f'\nGenerated {len(rows)} continuations. Reports: {output}')
    print(f'Checks: 10/10 passed\nElapsed: {perf_counter() - start:.2f}s')
    print('Generation Quality Evaluation: PASSED (evaluation procedure only)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--version', type=int, default=1, help='独立评估输出版本；不改变上游 v002')
    parser.add_argument('--checkpoint-dir', type=Path, default=CHECKPOINTS)
    parser.add_argument('--tokenizer-path', type=Path, default=TOKENIZER)
    parser.add_argument('--dataset-dir', type=Path)
    args = parser.parse_args()
    if args.version <= 0:
        parser.error('--version must be positive')
    verify(args.device, args.version, args.checkpoint_dir, args.tokenizer_path, args.dataset_dir)
