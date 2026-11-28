#!/usr/bin/env bash
# EXP001: data preparation + formal YAML + preflight. Never starts training.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/root/LLM_From_Scratch_to_Chat}"
BASE="${BASE:-/root/rivermind-data}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$BASE/venvs/llm_from_scratch_to_chat}"
export PATH="$HOME/.local/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0,1
export TRITON_DEFAULT_FP_FUSION=1

CKPT="$BASE/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt"
TOKENIZER="$BASE/b08_exp001/results/run_tokenizer.json"
DATA="${DATA:-$BASE/sft_datasets/exp001_minimind2_mini512_v001}"
RUN="${RUN:-$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001}"
ENCODE_BATCH_SIZE="${ENCODE_BATCH_SIZE:-1024}"
NUM_THREADS="${NUM_THREADS:-8}"
MODULE=Workflows.Phase_C_SFT.workflow02_prepare_formal_sft

cd "$PROJECT_DIR"
test -f Workflows/Phase_C_SFT/workflow02_prepare_formal_sft.py
test -f Experiment_Settings/sft_configures/exp001_sft_formal_template.yaml
test -f Test/test_phase_C/test_phasec02_formal_sft.py
test -x "$UV_PROJECT_ENVIRONMENT/bin/python"
test -s "$CKPT"
test -s "$TOKENIZER"
command -v uv >/dev/null

# Explicitly use the same venv for pip check and uv run. Do not create/sync a new one.
export VIRTUAL_ENV="$UV_PROJECT_ENVIRONMENT"
export PATH="$VIRTUAL_ENV/bin:$PATH"
PY=(uv run --no-sync python)
WF=("${PY[@]}" -m "$MODULE")

LOG_DIR="$BASE/sft_verification/C08_Preparation"
mkdir -p "$LOG_DIR"
LOG=$(mktemp "$LOG_DIR/prepare_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")
# tee each step synchronously; pipefail preserves errors from the actual command.
log() { printf '\n%s\n' "$*" | tee -a "$LOG"; }
run() { "$@" 2>&1 | tee -a "$LOG"; }
trap 'rc=$?; if (( rc != 0 )); then printf "\nC08_PREPARATION_FAILED (exit=%s). See %s\n" "$rc" "$LOG" >&2; fi' EXIT

log "=== 1/4 Environment and new targeted tests ==="
run uv lock --check
run uv pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"
run "${PY[@]}" -m pytest Test/test_phase_C/test_phasec02_formal_sft.py -q
run nvidia-smi

log "=== 2/4 Formal data and config preparation ==="
if [[ -e "$RUN" || -L "$RUN" ]]; then
    # Existing plan: do not recreate, overwrite or accidentally use another run.
    test -s "$RUN/training_plan.json"
    test -s "$RUN/formal_sft.yaml"
    log "Existing training plan found; reuse only after matching selected paths."
else
    extra=()
    if [[ -e "$DATA" || -L "$DATA" ]]; then
        log "Existing data found; request verified reuse, not re-encoding."
        extra+=(--reuse-prepared)
    fi
    run "${WF[@]}" prepare \
        --base-checkpoint "$CKPT" --tokenizer "$TOKENIZER" \
        --storage-dir "$BASE/sft_raw" --output "$DATA" --run-dir "$RUN" \
        --encode-batch-size "$ENCODE_BATCH_SIZE" --num-threads "$NUM_THREADS" \
        "${extra[@]}"
fi
# Prevent a rerun from reviewing one plan while checking another dataset.
run "${PY[@]}" -c '
import json, sys
from pathlib import Path
from Workflows.Phase_C_SFT.workflow02_prepare_formal_sft import source_digest
run, data, base, tok = map(lambda s: Path(s).resolve(), sys.argv[1:])
p = json.loads((run / "training_plan.json").read_text())
for key, expected in {"base_checkpoint":base, "tokenizer":tok, "data_root":data,
                      "dataset":data/"dataset", "config":run/"formal_sft.yaml"}.items():
    if Path(p[key]).resolve() != expected:
        raise SystemExit(f"Plan path mismatch: {key}")
if p["source_sha256"] != source_digest():
    raise SystemExit("Old plan source identity differs. Keep existing assets; use a new RUN path and reuse verified DATA if no training has started.")
print("Selected plan paths and source identity match")
' "$RUN" "$DATA" "$CKPT" "$TOKENIZER"

log "=== 3/4 Review real corpus and formal configuration ==="
for f in "$DATA/audit_report.json" "$DATA/review_samples.jsonl" "$RUN/formal_sft.yaml" "$RUN/training_plan.json"; do
    log "--- $f ---"
    run cat "$f"
done
log "Review required: B09 Base Model human quality assessment; corpus license/upstream terms; sampled content, filtering statistics and training budget."
log "B09 reference: Verification_Evidence/B09_EXP001_Final_Evaluation/ (blind review according to the original protocol)."
log "Type APPROVE only if you have actually completed and accepted all of these reviews. Otherwise leave pending."

answer=""
if [[ -t 0 ]]; then
    printf 'Confirm all reviews [APPROVE / Enter to leave pending]: '
    read -r answer || answer=""
else
    log "No interactive terminal. Human approval cannot be recorded automatically."
fi
log "=== 4/4 Final readiness check (no training) ==="
if [[ "$answer" == APPROVE ]]; then
    run "${WF[@]}" check --run-dir "$RUN" --reviewed
    expected=C08_READY_FOR_FIRST20
else
    run "${WF[@]}" check --run-dir "$RUN"
    expected=C08_REVIEW_PENDING
fi
run "${PY[@]}" -c '
import json, sys
from pathlib import Path
p = json.loads(Path(sys.argv[1]).read_text())
expected = sys.argv[2]
if p["status"] != expected or p["formal_training_authorized"] is not (expected == "C08_READY_FOR_FIRST20"):
    raise SystemExit("Unexpected readiness status")
print(p["status"])
if p["formal_training_authorized"]:
    print("\nSTART (manual only):\n" + p["commands"]["start"])
    if p["commands"]["resume"]:
        print("\nRESUME (after checking first 20 steps):\n" + p["commands"]["resume"])
' "$RUN/readiness.json" "$expected"
log "Readiness: $RUN/readiness.json"
log "Log: $LOG"
log "No formal training was started."
