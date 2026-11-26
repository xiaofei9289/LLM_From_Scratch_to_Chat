#!/usr/bin/env bash
# B07-A.2: real-corpus single-device CPU and GPU FP32 pilot.
# Run from project root; no dependency installation or source changes.
set -Eeuo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUTF8=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

TEMPLATE=Experiment_Settings/pretraining_configures/local_pilot_tiny.yaml
[[ -f "$TEMPLATE" && -d Workflows/Phase_B_Base_Model_Scaling ]] || {
  echo 'Run from the project root.' >&2; exit 1;
}
BASE="${PILOT_ROOT:-/root/rivermind-data/llm_local_pilot}"
mkdir -p "$BASE"
BASE="$(cd "$BASE" && pwd -P)"
export PILOT_DIR
PILOT_DIR="$(mktemp -d "$BASE/b07a2_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX")"
trap 'rc=$?; echo "[FAIL] exit=$rc; inspect $PILOT_DIR" >&2; exit "$rc"' ERR
printf 'Pilot artifacts: %s\n' "$PILOT_DIR"

# Resolve a real commit once, not a moving main URL. An explicit revision can be reused.
HF_HUB_OFFLINE=0 uv run --no-sync python - <<'PY' | tee "$PILOT_DIR/source_selection.log"
import os, re
from pathlib import Path
import yaml
from huggingface_hub import HfApi
root = Path(os.environ['PILOT_DIR'])
repo = 'Salesforce/wikitext'
filename = 'wikitext-2-raw-v1/train-00000-of-00001.parquet'
revision = os.environ.get('WIKITEXT_REVISION')
if not revision:
    info = HfApi().dataset_info(repo_id=repo, revision='main')
    revision = info.sha
if not revision or not re.fullmatch(r'[0-9a-fA-F]{40}', revision):
    raise ValueError(f'Expected a 40-character commit SHA: {revision!r}')
uri = f'hf://datasets/{repo}@{revision.lower()}/{filename}'
settings = yaml.safe_load(Path('Experiment_Settings/pretraining_configures/local_pilot_tiny.yaml').read_text(encoding='utf-8'))
settings['preparation']['source'].update(train_source=uri, val_source=None,
    use_manifest=False, val_ratio=0.1, seed=42, download_dir=str(root/'downloads'))
settings['output']['root_dir'] = str(root/'experiments')
(root/'local_pilot.yaml').write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding='utf-8')
print('Source:', uri)
print('Split: deterministic document hash, seed=42, val_ratio=0.1')
print('Config:', root/'local_pilot.yaml')
PY

run_pilot() {
  local name="$1" device="$2" visible="$3" offline="$4"
  CUDA_VISIBLE_DEVICES="$visible" HF_HUB_OFFLINE="$offline" \
    uv run --no-sync python -m Workflows.Phase_B_Base_Model_Scaling.workflow06_local_pilot \
    --config "$PILOT_DIR/local_pilot.yaml" \
    --prepared-dir "$PILOT_DIR/prepared_$name" \
    --output-root "$PILOT_DIR/experiments" \
    --run-id "pilot_$name" --steps 4 --pause-step 2 --device "$device" \
    --prompt 'The history of' 2>&1 | tee "$PILOT_DIR/pilot_$name.log"
}

check_pilot() {
  uv run --no-sync python - "$1" <<'PY'
import json, os, sys
from pathlib import Path
name = sys.argv[1]
root = Path(os.environ['PILOT_DIR'])
prep = root/f'prepared_{name}'
run = root/'experiments'/'local_pilot_tiny'/f'pilot_{name}'
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
audit = read(prep/'corpus_audit.json')
stats = read(prep/'dataset_stats.json')
source = read(prep/'source_manifest.json')
manifest = read(run/'experiment_manifest.json')
result = read(run/'local_pilot_result.json')
assert (prep/'_SUCCESS').is_file()
assert (prep/'dataset'/'_SUCCESS').is_file()
assert audit['train_val_overlap'] == 0
assert stats['train']['samples'] > 0 and stats['val']['samples'] > 0
assert source['files'] and not source['mutable_hf_urls']
assert manifest['status'] == 'completed'
assert [s['status'] for s in manifest['sessions']] == ['paused','completed']
assert result['checkpoint_step'] == 4
assert result['sessions'] == ['paused','completed']
assert (run/'checkpoints'/'checkpoint_step_2.pt').is_file()
assert (run/'checkpoints'/'checkpoint_step_4.pt').is_file()
assert (run/'tokenizer.json').is_file()
print(f'[PASS] {name}: preparation, audit, dataset, checkpoint, resume and inference')
print('Dataset statistics:', json.dumps(stats, ensure_ascii=False))
print('Source files:', json.dumps(source['files'], ensure_ascii=False))
print('Result:', json.dumps(result, ensure_ascii=False))
PY
}

# Online first pass downloads the actual source via the project's hf:// path.
run_pilot cpu cpu '' 0
check_pilot cpu | tee "$PILOT_DIR/acceptance_cpu.log"

# Offline second pass exercises the same project's HF cache path; failure stops the run.
run_pilot gpu cuda 0 1
check_pilot gpu | tee "$PILOT_DIR/acceptance_gpu.log"

uv run --no-sync python - <<'PY' | tee "$PILOT_DIR/final_summary.txt"
import json, os
from pathlib import Path
root = Path(os.environ['PILOT_DIR'])
def read(mode, file):
    return json.loads((root/f'prepared_{mode}'/file).read_text(encoding='utf-8'))
a, b = (read(m, 'source_manifest.json') for m in ('cpu','gpu'))
assert a['files'] == b['files'], 'Raw source identities differ'
a, b = (read(m, 'dataset_stats.json') for m in ('cpu','gpu'))
for key in ('tokenizer_sha256','dataset_sha256','train','val'):
    assert a[key] == b[key], f'Prepared data mismatch: {key}'
print('[PASS] CPU/GPU source identities and prepared data fingerprints match')
print('[PASS] GPU Pilot reused the HF source with HF_HUB_OFFLINE=1')
print('RESULT: B07-A.2 real-corpus CPU and single-GPU FP32 pilot checks passed')
print('Artifacts:', root)
print('Note: this is functional validation, not a benchmark or formal pretraining run.')
PY
