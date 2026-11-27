#!/usr/bin/env bash
# Poll gpuhome until formal prep tmux pipeline exits; wake agent once.
set -u
INTERVAL="${FORMAL_PREP_WATCH_INTERVAL:-300}"

while true; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 gpuhome bash -s <<'REMOTE' 2>/dev/null
LOG=/workspace/LLM_From_Scratch_to_Chat/formal_data_preparation.log
FILL=/workspace/LLM_From_Scratch_to_Chat/modelscope_fill.log
FV=/root/rivermind-data/llm_experiments/formal_preparation/formal_v001
alive=0
tmux has-session -t formal_prep 2>/dev/null && alive=1
pgrep -f 'fill_fineweb_from_modelscope\.py' >/dev/null 2>&1 && alive=1
pgrep -f 'workflow08_prepare_formal_corpus' >/dev/null 2>&1 && alive=1
# Prefer real prep/fill PIDs over the wrapper cmdline that merely mentions the script name.
if pgrep -f '[b]ash \./run_formal_data_preparation\.sh' >/dev/null 2>&1; then alive=1; fi
last244=$(grep -oE '\[[A-Z]+\] [0-9]+/244' "$LOG" 2>/dev/null | tail -1)
lastfill=$(grep -oE '\[(PASS|SKIP|FIX|FAIL)\] [0-9]+/243' "$FILL" 2>/dev/null | tail -1)
acc=$(ls "$FV"/*_accepted.json 2>/dev/null | wc -l)
summary=0
[ -f "$FV/final_summary.json" ] && summary=1
tail1=$(tail -n 1 "$LOG" 2>/dev/null)
if [ "$alive" = "0" ]; then
  echo "DONE alive=0 acc=$acc summary=$summary last=$last244 fill=$lastfill tail=$tail1"
  exit 0
fi
echo "RUNNING alive=1 acc=$acc summary=$summary last=$last244 fill=$lastfill"
REMOTE
) || out='SSH_FAIL'

  ts=$(date -u +'%Y-%m-%dT%H:%M:%SZ')
  printf 'POLL %s %s\n' "$ts" "$(printf '%s' "$out" | tr '\n' ' ' | tail -c 300)"
  if printf '%s\n' "$out" | grep -q '^DONE '; then
    status_line=$(printf '%s\n' "$out" | grep '^DONE ' | tail -1)
    status_json=$(printf '%s' "$status_line" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read().strip()))')
    echo "AGENT_LOOP_WAKE_formal_prep {\"prompt\":\"远程正式数据准备进程已结束。请立刻核查：tmux formal_prep、相关进程、EXP001/002/003 accepted、final_summary、modelscope_fill.log 与 formal_data_preparation.log 尾部、成功或失败原因，然后用中文简洁告知用户最终结果。\",\"status\":${status_json}}"
    exit 0
  fi

  sleep "$INTERVAL"
done
