#!/usr/bin/env python3
"""Fill missing FineWeb parquet shards via ModelScope CDN into the HF cache layout.

Reuses download_formal_corpus.sh embedded REMOTE metadata (size + sha256).
Does not call Hugging Face. Safe to re-run: existing matching files are skipped.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

MS_DATASET = os.environ.get(
    'MODELSCOPE_FINEWEB_DATASET',
    'AI-ModelScope/fineweb-edu-100b-shuffle',
)
MS_BASE = f'https://modelscope.cn/datasets/{MS_DATASET}/resolve/master'


def load_remote_manifest(project_root: Path) -> dict:
    text = (project_root / 'download_formal_corpus.sh').read_text(encoding='utf-8')
    match = re.search(r"REMOTE = json\.loads\(r'''\n(\{.*?\})\n'''\)", text, re.S)
    if not match:
        raise SystemExit('Could not parse REMOTE JSON from download_formal_corpus.sh')
    return json.loads(match.group(1))


def sha256_file(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def download(url: str, dest: Path, expected_bytes: int, expected_sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dest.name + '.', suffix='.partial', dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'rivermind-modelscope-fill/1.0'})
        with urllib.request.urlopen(req, timeout=600) as response, tmp.open('wb') as out:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        size = tmp.stat().st_size
        if size != expected_bytes:
            raise ValueError(f'size mismatch: {size} != {expected_bytes}')
        digest = sha256_file(tmp)
        if digest != expected_sha:
            raise ValueError(f'SHA256 mismatch: {digest} != {expected_sha}')
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def main() -> int:
    project_root = Path(__file__).resolve().parent
    root = Path(os.environ.get('LLM_CORPUS_ROOT', '/root/rivermind-data/llm_experiments')).resolve()
    remote = load_remote_manifest(project_root)
    fine = remote['fineweb']
    repo, revision = fine['repo'], fine['revision']
    key = hashlib.sha256(f'{repo}@{revision}'.encode()).hexdigest()
    cache = root / 'raw' / 'fineweb_edu' / 'huggingface' / key
    # exp003 needs train shards 0..239 plus eval 1820/1821/1822
    needed = []
    for entry in fine['files']:
        index = int(entry['path'].split('_')[1].split('.')[0])
        if index < 240 or index in (1820, 1821, 1822):
            needed.append(entry)

    print(f'Cache: {cache}')
    print(f'ModelScope: {MS_DATASET}')
    print(f'Needed: {len(needed)} files')

    ok = skip = fail = 0
    for i, entry in enumerate(needed, 1):
        name = entry['path']
        dest = cache / name
        exp_bytes = entry['bytes']
        exp_sha = entry['remote_sha256']
        if dest.is_file():
            size = dest.stat().st_size
            if size == exp_bytes and sha256_file(dest) == exp_sha:
                print(f'[SKIP] {i}/{len(needed)} {name} | reused | {size:,} bytes')
                skip += 1
                continue
            print(f'[FIX]  {i}/{len(needed)} {name} | local mismatch; re-download')
            dest.unlink()
        url = f'{MS_BASE}/{name}'
        try:
            download(url, dest, exp_bytes, exp_sha)
            print(f'[PASS] {i}/{len(needed)} {name} | modelscope | {exp_bytes:,} bytes | SHA256={exp_sha}')
            ok += 1
        except Exception as exc:
            print(f'[FAIL] {i}/{len(needed)} {name}: {type(exc).__name__}: {exc}', file=sys.stderr)
            fail += 1
            return 1

    print(f'RESULT: PASS — downloaded={ok} reused={skip} failed={fail} total={len(needed)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
