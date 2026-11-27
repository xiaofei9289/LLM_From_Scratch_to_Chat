"""Collect B07-A.3 final evidence and a transfer inventory (no data copies)."""
import argparse
import hashlib
import json
import os
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

EXPS = ('EXP001', 'EXP002', 'EXP003')
CHUNK = 8 * 1024 * 1024


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path, aggregate=None):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
            if aggregate is not None:
                aggregate.update(block)
    return h.hexdigest()


def collect(root, project, output):
    root, project = root.resolve(), project.resolve()
    old = root / 'formal_preparation/formal_v001'
    run = root / 'formal_preparation/formal_v002'
    summary = read(run / 'final_summary.json')
    require(set(summary) == set(EXPS), 'Expected all three accepted experiments')
    evidence, inventory = {}, {}

    def add(path, role, expected=None, include=False, digest=None):
        path = Path(path).resolve(strict=True)
        require(path.is_file() and path.is_relative_to(root), f'Invalid data path: {path}')
        size = path.stat().st_size
        if expected is not None:
            require(size == expected['bytes'], f'Size mismatch: {path}')
            if digest is not None:
                require(digest == expected['sha256'], f'SHA mismatch: {path}')
        if digest is None:
            digest = expected['sha256'] if expected is not None else sha(path)
        rel = path.relative_to(root).as_posix()
        record = {'path': rel, 'bytes': size, 'sha256': digest, 'role': role,
                  'sha256_basis': 'recomputed' if expected is None or include else 'recorded in accepted evidence'}
        if rel in inventory:
            require(all(record[k] == inventory[rel][k] for k in ('bytes', 'sha256')), f'Conflicting identity: {path}')
        else:
            inventory[rel] = record
        if include:
            require(sha(path) == digest, f'Evidence SHA mismatch: {path}')
            evidence['data/' + rel] = path
        return record

    raw_manifest = root / 'reports/raw_corpus_exp003_verified.json'
    raw = read(raw_manifest)
    require(raw['file_count'] == len(raw['files']) == 244, 'Raw manifest incomplete')
    for row in raw['files']:
        add(row['path'], 'raw', expected=row)
    add(raw_manifest, 'report', include=True)
    for path in (old/'policy.json', run/'policy.json', run/'migration_report.json',
                 run/'final_summary.json', run/'tokenizers_and_reports.zip'):
        add(path, 'report', include=True)
    with zipfile.ZipFile(run/'tokenizers_and_reports.zip') as z:
        require(z.testzip() is None, 'Original report ZIP CRC failed')

    for exp in EXPS:
        marker = run/f'{exp}_accepted.json'
        result = read(marker)
        require(result == summary[exp] and result['experiment'] == exp, f'{exp}: summary mismatch')
        require(result['formal_training_frozen'] is False, f'{exp}: unexpected training status')
        add(marker, 'accepted', include=True)
        owner = old if exp != 'EXP003' else run
        if exp != 'EXP003':
            original = old/marker.name
            require(read(original) == result, f'{exp}: inherited marker mismatch')
            add(original, 'accepted', include=True)
        prepared = Path(result['prepared_dir']).resolve(strict=True)
        require(prepared.is_relative_to(owner), f'{exp}: prepared path outside expected run')
        for item in result['evidence']:
            path = Path(item['path'])
            add(path, 'report', expected=item, include=True)
            if path.name == 'split_report.json':
                for row in read(path)['files'].values():
                    add(row['path'], 'split', expected=row)
        stats = read(prepared/'dataset_stats.json')
        require(stats == result['stats'], f'{exp}: stats mismatch')
        tok = add(prepared/'tokenizer.json', 'tokenizer', include=True)
        require(tok['sha256'] == stats['tokenizer_sha256'], f'{exp}: tokenizer mismatch')
        corpus = prepared/'dataset'
        add(prepared/'_SUCCESS', 'marker', include=True)
        add(corpus/'_SUCCESS', 'marker', include=True)
        aggregate = hashlib.sha256()
        # Same file order and framing as pipeline05_checkpoint.dataset_fingerprint.
        for split in ('train', 'val') if stats['fingerprint_includes_validation'] else ('train',):
            names = [f'{split}.bin', f'{split}.offsets.bin', f'{split}.meta.json',
                     f'indices/{split}_document_idx.npy', f'indices/{split}_sample_idx.npy',
                     f'indices/{split}_shuffle_idx.npy']
            meta = f'indices/{split}_index_meta.json'
            if (corpus/meta).is_file():
                names.append(meta)
            for name in names:
                path = corpus/name
                aggregate.update(name.encode('utf-8'))
                aggregate.update(path.stat().st_size.to_bytes(8, 'big'))
                add(path, 'dataset', digest=sha(path, aggregate), include=name.endswith('.json'))
        require(aggregate.hexdigest() == stats['dataset_sha256'], f'{exp}: Dataset fingerprint mismatch')
        # Preserve any additional dataset files for transfer, but not in the light ZIP.
        for path in sorted(corpus.rglob('*')):
            if path.is_file() and path.relative_to(root).as_posix() not in inventory:
                add(path, 'dataset', include=path.suffix == '.json')
        print(f'[PASS] {exp}: Dataset SHA256 and tokenizer verified', flush=True)

    for name in ('formal_v002_resume.log', 'workflow10_check_only.log', 'verify_dp_p0_p1_cloud.log',
                 'formal_data_preparation.log', 'cloud_full_verification.txt'):
        p = project/name
        if p.is_file():
            evidence['project/'+name] = p
    for folder in (project/'outputs/verification/dp_p0_p1', root/'benchmarks/dp_8shards_20261126_132657'):
        if folder.is_dir():
            for p in sorted(folder.rglob('*')):
                if p.is_file() and p.suffix in ('.json', '.csv', '.xml', '.log') and p.stat().st_size <= 16*1024*1024:
                    # Benchmark artifacts are optional; restrict to actual report files.
                    if folder.is_relative_to(root) and not (p.name.startswith('profile_') or p.name.startswith('data_preparation_benchmark')):
                        continue
                    prefix, base = ('data/', root) if p.is_relative_to(root) else ('project/', project)
                    evidence[prefix+p.relative_to(base).as_posix()] = p
    records = sorted(inventory.values(), key=lambda r: r['path'])
    total = sum(r['bytes'] for r in records)
    info = {'source_root': str(root), 'created_utc': datetime.now(timezone.utc).isoformat(),
            'files': records, 'total_bytes': total, 'file_count': len(records),
            'source_disk_free_bytes': shutil.disk_usage(root).free,
            'scope': 'Transfer inventory, not a backup; raw and split SHA256 from accepted reports, size checked; Dataset and tokenizer hashes recomputed. No cache or failed attempts.'}
    output = output.resolve()
    require(not output.exists(), f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(tmp, 'x', compression=zipfile.ZIP_DEFLATED) as z:
            for name, p in sorted(evidence.items()):
                z.write(p, name)
            z.writestr('migration_inventory.json', json.dumps(info, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None, 'Evidence ZIP CRC failed')
        tmp.rename(output)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f'[PASS] Evidence ZIP: {output}', flush=True)
    print(f'Transfer inventory: {len(records)} files; {total/2**30:.2f} GiB (not copied)', flush=True)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/root/rivermind-data/llm_experiments'))
    p.add_argument('--project', type=Path, default=Path('/workspace/LLM_From_Scratch_to_Chat'))
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    output = args.output or args.root/'reports'/f'B07_A3_final_evidence_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.zip'
    collect(args.root, args.project, output)


if __name__ == '__main__':
    main()
