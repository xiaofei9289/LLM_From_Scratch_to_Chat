#!/usr/bin/env bash
# B07-A.3.3–A.3.6; data preparation only (no model training).
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1
export LLM_CORPUS_ROOT="${LLM_CORPUS_ROOT:-/root/rivermind-data/llm_experiments}"
export TMPDIR="$LLM_CORPUS_ROOT/tmp"
mkdir -p "$TMPDIR"
[[ -f pyproject.toml && -f download_formal_corpus.sh ]] || { echo 'Install bundle into project root first.' >&2; exit 1; }
# Lock prevents simultaneous preparation of the same root; interrupted processes release it.
exec 9>"$LLM_CORPUS_ROOT/.formal_data_preparation.lock"
flock -n 9 || { echo 'Another preparation process is running.' >&2; exit 1; }
uv run --no-sync python -u -m Workflows.Phase_B_Base_Model_Scaling.workflow08_prepare_formal_corpus "$@"
