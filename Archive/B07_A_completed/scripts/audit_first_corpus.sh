#!/usr/bin/env bash
# B07-A.3.3.2: first-batch audit and MiniMind deterministic four-way split.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1
export LLM_CORPUS_ROOT="${LLM_CORPUS_ROOT:-/root/rivermind-data/llm_experiments}"
export TMPDIR="$LLM_CORPUS_ROOT/tmp"
mkdir -p "$TMPDIR"
[[ -d Step00_corpus && -f pyproject.toml ]] || { echo 'Run from project root' >&2; exit 1; }
uv run --no-sync python -u - <<'PY'
import hashlib
import json
import os
import sqlite3
from contextlib import ExitStack, closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from Step00_corpus.corpus02_reader import iter_documents
from Step00_corpus.corpus01_sources import parse_hf_source

root = Path(os.environ['LLM_CORPUS_ROOT']).resolve()
manifest_path = root / 'reports/raw_corpus_first_verified.json'
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
records = manifest['files']
expected = {'pretrain_hq.jsonl': 'unsplit', **{f'shard_{i:05d}.parquet': 'train' for i in range(4)},
            'shard_01820.parquet': 'calibration', 'shard_01821.parquet': 'test', 'shard_01822.parquet': 'validation'}
assert manifest['batch'] == 'first' and len(records) == 8
files = {}

def verify(record):
    path = Path(record['path'])
    repo, rev, name = parse_hf_source(record['source'])
    wanted = ('jingyaogong/minimind_dataset', 'f66c92ca277fe7a71a217a1d1e8d43a84684f934') if name == 'pretrain_hq.jsonl' else ('karpathy/fineweb-edu-100b-shuffle', '4c8f30d6756da75362432a4d5569e1b229263b71')
    if (repo, rev) != wanted or name != path.name or record['candidate_role'] != expected[name]:
        raise ValueError(f'Unexpected source: {record}')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if path.stat().st_size != record['bytes'] or digest != record['sha256']:
        raise ValueError(f'Raw file changed: {path}')
    return path

for record in records:
    path = verify(record)
    if path.name in files:
        raise ValueError('Duplicate raw manifest entry')
    files[path.name] = path
if set(files) != set(expected):
    raise ValueError('Unexpected first-batch file set')
print('[PASS] 8 raw file identities rechecked')
# Unique version; never overwrite previous outputs. _SUCCESS only after all checks.
stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out = root / 'corpus_audits' / f'first_{stamp}'
mini = out / 'EXP001'
mini.mkdir(parents=True, exist_ok=False)
splits = ('train', 'validation', 'calibration', 'test')

def stats():
    return dict(reader_documents=0, whitespace_only=0, documents=0, characters=0, utf8_bytes=0,
                min_chars=None, max_chars=0, duplicate_documents=0, retained_documents=0)

def record_doc(db, group, text, info):
    info['reader_documents'] += 1
    if not text.strip():
        info['whitespace_only'] += 1
        return None
    raw = text.encode('utf-8')
    length = len(text)
    info['documents'] += 1
    info['characters'] += length
    info['utf8_bytes'] += len(raw)
    info['min_chars'] = length if info['min_chars'] is None else min(info['min_chars'], length)
    info['max_chars'] = max(info['max_chars'], length)
    digest = hashlib.sha256(raw).digest()
    duplicate = db.execute('INSERT OR IGNORE INTO docs VALUES (?,?)', (group, digest)).rowcount == 0
    info['duplicate_documents'] += int(duplicate)
    return duplicate

def overlaps(db):
    return {f'{a}__{b}': db.execute('SELECT count(*) FROM docs a JOIN docs b ON a.digest=b.digest WHERE a.split=? AND b.split=?', (a,b)).fetchone()[0]
            for i,a in enumerate(splits) for b in splits[i+1:]}

with TemporaryDirectory(prefix='first_audit_') as tmp, closing(sqlite3.connect(Path(tmp)/'hashes.sqlite')) as db:
    db.execute('CREATE TABLE docs (split TEXT, digest BLOB, PRIMARY KEY(split,digest)) WITHOUT ROWID')
    mstats = {s: stats() for s in splits}
    with ExitStack() as stack:
        writers = {s: stack.enter_context((mini/f'{s}.jsonl').open('w', encoding='utf-8', newline='\n')) for s in splits}
        for text in iter_documents(files['pretrain_hq.jsonl']):
            score = int.from_bytes(hashlib.sha256(f'42:{text}'.encode('utf-8')).digest()[:4], 'big') / 2**32
            split = 'train' if score < .99 else 'validation' if score < .995 else 'calibration' if score < .9975 else 'test'
            info = mstats[split]
            duplicate = record_doc(db, split, text, info)
            if duplicate is None or (duplicate and split != 'train'):
                continue
            writers[split].write(json.dumps({'text': text}, ensure_ascii=False)+'\n')
            info['retained_documents'] += 1
    moverlap = overlaps(db)
    if any(moverlap.values()) or any(not s['retained_documents'] for s in mstats.values()):
        raise ValueError('MiniMind split overlap or empty split')
    print('[PASS] EXP001 deterministic split; exact cross-split overlaps=0')
    print(json.dumps(mstats, ensure_ascii=False, indent=2))
    db.execute('DELETE FROM docs')
    fstats = {s: stats() for s in splits}
    for name, path in files.items():
        if name == 'pretrain_hq.jsonl':
            continue
        role = expected[name]
        info = fstats[role]
        for text in iter_documents(path):
            record_doc(db, role, text, info)
        print(f'[SCANNED] {name} ({role})')
    foverlap = overlaps(db)
    if any(not s['documents'] for s in fstats.values()):
        raise ValueError('FineWeb source contains an empty split')
    for s in fstats.values():
        s.pop('retained_documents')  # no FineWeb split outputs at this stage
    print('[PASS] FineWeb first batch readable; overlaps measured, not yet cleaned')
    print(json.dumps({'stats':fstats, 'exact_overlap':foverlap}, ensure_ascii=False, indent=2))
# Check original file identities again before publishing.
for r in records:
    verify(r)
artifacts = {}
for split in splits:
    path = mini/f'{split}.jsonl'
    with path.open('rb') as f:
        artifacts[split] = {'path': str(path), 'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(f,'sha256').hexdigest()}
report = {'source_manifest': str(manifest_path), 'raw_files': records,
          'scope': 'exact UTF-8 text only, existing reader yields nonempty strings; whitespace-only skipped; no near-duplicate audit; no tokenizer or model training',
          'EXP001': {'seed':42, 'hash':'sha256(42:text), first 32 bits / 2**32', 'ratios':[.99,.005,.0025,.0025],
                     'stats_before_eval_dedup':mstats, 'exact_overlap':moverlap, 'split_files':artifacts},
          'fineweb_first': {'train_shards':4, 'stats':fstats, 'exact_overlap':foverlap, 'status':'provisional; no evaluation set frozen; rescan full train before final eval selection'}}
(out/'corpus_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
(out/'_SUCCESS').touch()
print(f'Artifacts: {out}')
print('RESULT: PASS — EXP001 four-way split and first-batch FineWeb content audit completed; FineWeb overlaps reported, not final acceptance.')
PY
