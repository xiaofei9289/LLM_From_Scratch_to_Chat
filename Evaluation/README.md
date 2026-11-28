# Phase E D-Lite-V Universal — configuration-driven automatic evaluation candidate

Input baseline: `LLM_From_Scratch_to_Chat_20261128_130013.zip`, SHA256 `c6022c2b5c78a189bd86e75e725dfbae829f98e37bd2e983ae3163c8361c8a0f`. No changes to Step00–07, training locks/configuration, historical raw evidence, or weights. Serving config/launch/benchmark/browser model discovery are updated; WorkerPool/generation unchanged. Install only the All-in-One Universal patch directly on 130013 (the earlier D-Lite-V patch is included and superseded). Applied and recorded as Commit `6185b65`; maintenance zip `LLM_From_Scratch_to_Chat_20261128_143923.zip` (SHA256 `b92a76615659aed98cc83d8296b9aacaa7afc43ec1d9b57353a9fea00353786e`). D-Lite-V is a project-specific name. No human rating or LLM-as-a-Judge, and no subjective quality approval gate. Operator authorization of training, identity/backup and deployment configuration is a different concern and remains intact.

## 1. Local acceptance (no model or dataset downloads)

From the repository root (do not use the frozen cloud training tree while backup is scanning):

```bash
cd /Users/xiaofei/01-LLM/project/LLM_From_Scratch_to_Chat
unset UV_PROJECT_ENVIRONMENT
uv run --no-sync python -m Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint --prepare-only
PY="$HOME/.venvs/llm-serving/bin/python"
"$PY" -m pytest Test/test_phase_A/test_step03_model.py Test/test_phase_A/test_step05_inference.py Test/test_phase_C Test/test_phase_D Test/test_phase_F Test/test_phase_E -q -rs
```

`100 cases; 120 planned turns` is the active v2 protocol. 177 tests collected in the current delivery environment: 160 passed, 17 skipped (15 absent tiktoken, one absent lm_eval, one absent Transformers). The previous 164-test candidate, 139/139 MacBook and browser PASS remain historical. Re-run browser smoke in the existing MacBook Serving environment: `"$PY" -m Test.test_phase_F.browser_smoke`. The new fixture uses exp003-sft model ID. Actual local HTTP FakeWorker and JS syntax passed; Chromium in this container was blocked by administrator policy. See `Verification_Evidence/D_Lite_V_Universal_130013_CPU/`. No formal weights or GPU were loaded.

## 2. Separate evaluation environment (candidate direct pins)

MacBook or cloud after backup/source identity has been settled. Do not install into training or Serving env. Use the repository root, not an installed wheel (Evaluation is not in the old package-discovery configuration).

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/llm-evaluation"
uv sync --locked --group dev --no-install-project
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
uv pip install --python "$PY" -r Evaluation/requirements.txt
uv pip check --python "$PY"
"$PY" -m pytest Test/test_phase_E Test/test_phase_D/test_phased02_joint_protocol.py -q -rs
mkdir -p Verification_Evidence/Phase_E_Model_Evaluation
uv pip freeze --python "$PY" > Verification_Evidence/Phase_E_Model_Evaluation/evaluation_freeze.txt
```

On cloud choose persistent `/root/rivermind-data/venvs/llm-evaluation` instead of `$HOME/.venvs/...`; no normal `uv sync` after extra pins are installed. This is a candidate direct dependency specification, not a tested complete transitive lock. Expected external integration tests must actually pass before formal run. The real dependency installation and dataset availability have not been verified in the delivery environment. Stop on dependency conflict, report the real output. Do not silently substitute tasks or package versions. Keep an exact `pip freeze` after success.

## 3. C09/D06 v2: formal joint run (once, single GPU)

After Quark backup PASS and historic C08 source identity+archive, synchronize the complete maintenance tree. C09.02 FP32 assistant NLL/PPL already archived; do not rerun. This C09/D06 entry uses the existing training-compatible environment, not the new evaluation dependencies.

```bash
cd /root/LLM_From_Scratch_to_Chat
BASE=/root/rivermind-data
TRAINPY="$BASE/venvs/llm_from_scratch_to_chat/bin/python"
SFT="$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001/checkpoints/checkpoint_step_18262.pt"
TOK="$BASE/b08_exp001/results/run_tokenizer.json"
CUDA_VISIBLE_DEVICES=0 "$TRAINPY" -m Workflows.Phase_D_Chat_Pipeline.workflow02_c09_d06_joint \
  --checkpoint "$SFT" --tokenizer "$TOK" --device cuda:0 \
  --output-root "$BASE/sft_verification/C09_D06_Joint_v2"
```

Expected successful completion marker `C09_D06_INTERFACE_PASS_AUTOMATED_EVALUATION_COMPLETE` only means asset/interface and complete automatic evaluation passed; scores can be zero. Report has exact generated turns, actual sampling metadata, constraints, category rates, failed turns and diagnostics. Missing/empty turns fail their planned rules. No `human_review.csv`. No automatic semantic or subjective naturalness score. Continuous conversation uses actual generated history, strict token budget (overflow recorded, remaining turns fail). Exact matching strips only outer whitespace; JSON is parsed strictly (duplicate keys, extra keys, type mismatches, invalid constants fail). Rates are descriptive, not a fabricated capability threshold. Character 4-gram repetition and textual special-marker detection are diagnostics, not correctness scores. EOS counts include actual sampled stop ID via existing GenerationMetadata. The 100 authored cases are NOT official IFEval and are not certified uncontaminated.

## 4. E01 freeze real data before evaluating any model

Use the same evaluation environment on the formal machine; all models run on the same single device. Candidate harness version 0.4.9.2; verified source API (`simple_evaluate(..., samples=...)`) and task names against upstream tag, not executed here. ARC-Easy test: fixed seed 42, up to 100. C-Eval validation: five preselected subjects (computer_network, operating_system, middle_school_mathematics, middle_school_history, high_school_geography), up to 20 each. If available count is smaller, use all in that subject, do not fill with new subjects. Frozen zero-shot, all four models raw plain text, batch1 FP32 TF32 off. `--output` must not exist. All experiments share the 512-token scoring cap, regardless of native model context. The frozen artifact includes exact selected indices and doc SHA256, task configs, dataset fingerprints, package versions and source hashes. Only real data freeze (not preparation of candidate source) constitutes E01 runtime completion.

```bash
BASE=/root/rivermind-data
PY="$BASE/venvs/llm-evaluation/bin/python"
RUN="$BASE/sft_verification/Phase_E_D_Lite_V_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$RUN"
P="$RUN/protocol.json"
R="$RUN/model_registry.json"
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow01_freeze_protocol --output "$P"
```

Use dataset caches/mirror only as necessary; must obtain the exact tasks, and freeze actual data before any output. No claim of full C-Eval/ARC leaderboard scores. Official task prompt and scoring functions are reused via lm-eval. Custom adapter uses BOS, moves trailing whitespace to continuation, uses joint encoding if the prefix is stable, explicit separate continuation encoding if not (audit counter); left truncation of context is counted and all candidate targets preserved. This is a disclosed tokenization variant, not exact reproduction of stock HF scoring. All models use the same policy; different tokenizers and train exposures limit causal interpretation. Multi-token target logprob is a sum across the correct shifted positions.

## 5. E02 freeze assets

Existing official Base from B09 is bound to SHA256, native strict Llama layout. Use local verified files. Do NOT use `trust_remote_code=True`. Own Base & SFT hashes fixed. Reference Chat must be the correct MiniMind2 104M non-MoE `full_sft_768.pth` (not RL/Reason/other model); require full official weights revision and SHA, plus official tokenizer_config.json (matching B09 tokenizer revision) SHA, native template. Its actual revision/hash/template are not independently established yet. The following command without Chat arguments produces a registry with reference_chat explicitly unavailable; E06 then cannot complete full comparison. Prefer establish its provenance BEFORE creating final registry and running models so no need to rebind results. Supply the five optional arguments together once verified. No downloads triggered by E02. Do not use guessed SHA or merely copy arbitrary file hash as proof of official provenance.

```bash
BASECKPT="$BASE/experiments/exp001_minimind_104m/EXP001_B0614_formal_001/checkpoints/checkpoint_step_10705.pt"
SFT="$BASE/experiments/exp001_minimind_104m/EXP001_SFT_formal_001/checkpoints/checkpoint_step_18262.pt"
TOK="$BASE/b08_exp001/results/run_tokenizer.json"
REFW="$BASE/b09_exp001/reference/hf_cache/models--jingyaogong--MiniMind2-Pytorch/snapshots/5a8310e48041044afb85ebee03edf133916f1851/pretrain_768.pth"
REFD="$BASE/b09_exp001/reference/hf_cache/models--jingyaogong--MiniMind2/snapshots/d18103e50a735dfb8ab801183be734bc635dfc22"
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow02_reference_models \
  --base "$BASECKPT" --sft "$SFT" --tokenizer "$TOK" \
  --reference-base "$REFW" --reference-tokenizer "$REFD/tokenizer.json" --reference-config "$REFD/config.json" \
  --smoke-device cuda:0 --output "$R"
```

To make the full registry add `--chat <official-local-full_sft_768.pth> --chat-sha <verified-weight-sha256> --chat-revision <full-official-commit> --chat-template <verified-tokenizer_config.json> --chat-template-sha <verified-config-sha256>` to the same command before first output. Do not literally execute placeholders. Strict native layout/model shape and parameter count checked. If official Chat uses a different architecture/layout/tokenizer, stop; create a reviewed new protocol/adapter instead of coercing weights. `--smoke-device` loads each available model and computes a finite likelihood, not a capability pass.

## 6. E03 standard MCQ and E04 verifiable Chat

E03 one run per model, only available models. Same protocol+registry bytes; no duplicate runs or results overwrite. In a partial registry omit reference_chat from loop.

```bash
for M in own_base reference_base own_sft reference_chat; do
  "$PY" -m Workflows.Phase_E_Model_Evaluation.workflow03_evaluate_base \
    --protocol "$P" --registry "$R" --model-id "$M" --device cuda:0 --output "$RUN/standard_$M.json" || break
done
```

E04 reuses the actual C09/D06 run directory (set JOINT to exact output), never regenerates own native chat. `reference_chat` runs identical 100 cases with native reference template and matching greedy/64-token budget. SFT vs Base controlled plain-text diagnostic uses 70 single-user cases from v2, same `User: ...\nAssistant:` prefix for both, separate from native Chat. Plain diagnostics currently record stop metadata as unknown, not inferred. Reference native metadata from sampled output IDs; actual template compatibility must be verified in E02. The strict match denominator includes missing/empty turns.

```bash
# JOINT must be set to the real C09_D06_Joint_v2/<run_id> printed by the prior command.
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow04_evaluate_chat \
  --registry "$R" --model-id own_sft --mode native_chat --joint-run "$JOINT" --output "$RUN/native_own_sft.json"
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow04_evaluate_chat \
  --registry "$R" --model-id reference_chat --mode native_chat --device cuda:0 --output "$RUN/native_reference_chat.json"
for M in own_base own_sft; do
  "$PY" -m Workflows.Phase_E_Model_Evaluation.workflow04_evaluate_chat \
    --registry "$R" --model-id "$M" --mode plain_text --device cuda:0 --output "$RUN/plain_$M.json" || break
done
```

No subjective ratings, no judge LLM, no external judge calls. Official IFEval is a possible separate future standard generation extension, not included in mandatory 100-case internal diagnostics; do not call these IFEval results. B09 `blind_review.csv` and old v1 prompts remain in historical snapshot, excluded from results. Old B09 archive scripts are not new execution entrypoints.

## 7. E05 single-GPU engine benchmark (after backup and other workloads stop)

Same GPU, software, precision, cache and batch size. Fixed synthetic token input lengths 32/128/256 including BOS and three identical semantic text fixtures separately; output forced 32/64 ordinary tokens with EOS disabled. No HTTP, no queue. Warmup=5 and repeat=20 per condition. Timing starts from prepared token IDs, TTFT is first sampled token, not first visible UTF-8 text. Decode throughput `(sampled_count-1)/(end-first_token)`. Record P50/P95 (nearest rank P95), real counts, actual CUDA allocator memory; no expected speedup. Compare all models on a quiet device, not during backup. Any non-default repeat/warmup or CPU run is labelled smoke-only.

```bash
for M in own_base reference_base own_sft reference_chat; do
  "$PY" -m Workflows.Phase_E_Model_Evaluation.workflow05_benchmark_inference \
    --protocol "$P" --registry "$R" --model-id "$M" --device cuda:0 \
    --idle-confirmed --output "$RUN/engine_$M.json" || break
done
```

F04 separately measures HTTP queue and multi-worker serving; do not mix E05 and F04 numbers.

## 8. E06 automatic report

Explicit results only, one artifact per model/condition. `E_PARTIAL_EVIDENCE` lists missing required evidence; `E_AUTOMATED_EVALUATION_COMPLETE` only when all 12 conditions exist and identities match. These statuses do not imply a capability threshold or model superiority. No new training. No human or LLM judge gate. Output report.json/report.md/SHA256SUMS.txt. Missing reference chat means missing evidence rather than invented scores. Reuse B09 BPB and C09 NLL/PPL with checksummed evidence, no rerun.

```bash
"$PY" -m Workflows.Phase_E_Model_Evaluation.workflow06_report \
  --protocol "$P" --registry "$R" --artifacts "$RUN"/standard_*.json "$RUN"/native_*.json "$RUN"/plain_*.json "$RUN"/engine_*.json \
  --output-dir "$RUN/final_report"
```

For incomplete experiments pass only actual existing result filenames explicitly, not unmatched shell globs. Preserve all artifact files and the exact registry/protocol. No single mixed score, no subjective naturalness or open-ended creativity inference. Test-set construction, normalization, sample coverage, potential contamination, and reference training differences remain limitations.


## 9. Universal configuration (EXP002 / EXP003; not yet authorized)

See the complete Chinese implementation contract and asset schema in `Development_Notes/Phase_E_Model_Evaluation/E07_multi_experiment_generalization.md`. `shared/` owns the standard tasks, diagnostic rules, byte-identical 100-case prompt file, and engine workload. `exp001/`, `exp002/`, `exp003/` each own an evaluation profile tied to their pretraining YAML. Future pending templates must be replaced with explicitly reviewed formal asset manifests; they deliberately fail closed. For future E02 use `--experiment exp002 --assets /actual/reviewed_assets.json --output ...`; C09/D06 and F launch/smoke use `--registry ...`. Legacy EXP001 flags still work. E04, E03, E05 and E06 consume the experiment registry. E07: `python -m Workflows.Phase_E_Model_Evaluation.workflow07_cross_experiment_report --reports /actual/exp001/report_dir /actual/exp002/report_dir --output-dir /actual/cross_output`. Requires compatible frozen protocol/environment for relevant conditions, preserves native context and actual input lengths; no cross-corpus BPB or composite score. Native Nanochat candidate supports the reviewed d6d86cb GPT/KVCache API and local trusted safe tokenizer JSON only; actual course_patch/reference layout and source versions still require E02 validation, no auto-download/pickle/remote code. No separate future C08 formal corpus/training authorization is implied.
