#!/usr/bin/env bash
# B07-A.3.2: metadata-only resource check; no corpus downloads or config changes.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUTF8=1
if [[ ! -f pyproject.toml || ! -d Step00_corpus ]]; then
  echo 'Run from the project root.' >&2; exit 1
fi
uv run --no-sync python - <<'PY'
import json
import os
import shutil
import sys
from pathlib import Path
from huggingface_hub import HfApi

GIB = 2**30
DATA = Path('/root/rivermind-data')
api = HfApi()
mini_repo = 'jingyaogong/minimind_dataset'
mini_rev = 'f66c92ca277fe7a71a217a1d1e8d43a84684f934'
mini_name = 'pretrain_hq.jsonl'
mini_sha = '82b19375460d44feb15937ea3712121b5292271cf18eb87407b6d3e27427c18b'
fine_repo = 'karpathy/fineweb-edu-100b-shuffle'
fine_rev = '4c8f30d6756da75362432a4d5569e1b229263b71'
train = [f'shard_{i:05d}.parquet' for i in range(240)]
eval_files = [f'shard_{i:05d}.parquet' for i in (1820, 1821, 1822)]

def metadata(repo, revision, paths):
    found = {}
    for start in range(0, len(paths), 50):
        for entry in api.get_paths_info(repo_id=repo, paths=paths[start:start+50],
                                        repo_type='dataset', revision=revision):
            if not hasattr(entry, 'size'):
                continue
            lfs = getattr(entry, 'lfs', None)
            sha = (lfs.get('sha256') if isinstance(lfs, dict)
                   else getattr(lfs, 'sha256', None))
            found[entry.path] = {'path': entry.path, 'bytes': entry.size,
                                 'remote_sha256': sha}
    missing = sorted(set(paths) - set(found))
    if missing:
        raise RuntimeError(f'{repo}@{revision} missing paths: {missing}')
    if any(type(x['bytes']) is not int or x['bytes'] <= 0 for x in found.values()):
        raise RuntimeError(f'{repo}: invalid file size metadata')
    return found

def total(files, names):
    return sum(files[n]['bytes'] for n in names)

print('=== B07-A.3.2 metadata-only budget check ===', flush=True)
print('HF endpoint:', api.endpoint, flush=True)
print('CPU visible:', os.cpu_count(), flush=True)
for line in Path('/proc/meminfo').read_text().splitlines():
    if line.startswith(('MemTotal:', 'MemAvailable:')):
        print(line, flush=True)
for path in (Path.cwd(), DATA):
    if not path.is_dir():
        raise SystemExit(f'Missing directory: {path}')
    print(f'{path}: {shutil.disk_usage(path).free/GIB:.2f} GiB free', flush=True)
try:
    mini = metadata(mini_repo, mini_rev, [mini_name])
    fine = metadata(fine_repo, fine_rev, train + eval_files)
except Exception as exc:
    print(f'[FAIL] Remote metadata: {type(exc).__name__}: {exc}', file=sys.stderr)
    raise SystemExit(1)
remote_sha = mini[mini_name]['remote_sha256']
if remote_sha is not None and remote_sha.lower() != mini_sha:
    raise SystemExit('[FAIL] MiniMind remote SHA256 differs from pinned design')
print('[PASS] Candidate remote paths and sizes resolved')
print('[INFO] MiniMind expected SHA256:', mini_sha)
print('[INFO] Remote SHA256:', remote_sha or 'unavailable; verify downloaded bytes')
m = total(mini, [mini_name])
raw = {'EXP001': m,
       'first_batch_shared': m + total(fine, train[:4] + eval_files),
       'EXP002_train_and_eval': total(fine, train[:80] + eval_files),
       'EXP003_train_and_eval': total(fine, train + eval_files),
       'all_shared': m + total(fine, train + eval_files)}
for label, size in raw.items():
    print(f'{label}: {size:,} bytes | {size/GIB:.3f} GiB')
print('=== Remote file manifest (metadata only) ===')
print(json.dumps({'minimind': {'repo': mini_repo, 'revision': mini_rev, 'files': list(mini.values())},
                  'fineweb': {'repo': fine_repo, 'revision': fine_rev, 'files': [fine[n] for n in train+eval_files]},
                  'raw_bytes': raw}, indent=2))
print('RESULT: metadata check passed; actual download, SHA256, token counts and peak resource usage remain unverified.')
PY
