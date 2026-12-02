# C01 — Shared Post-training Pipeline (candidate)

## Scope and preservation

Base → Mid-training → SFT and direct Base → SFT are supported. The shared execution body lives in `Step06_post_training/post06_sft_train.py`; `post08_post_training.py` is only a generic CLI. The old `run_sft()` API, old two-argument `read_parent_checkpoint()`, old `sft_v1` storage and old task identity are retained. `PostTrainingDataset`, `PostTrainingTrainer`, and `PostTrainingMonitor` are aliases for the existing masked engine, not duplicate implementations. New explicit transitions bind stage, scope, parent SHA256, completed step budget, objective, and (for Mid → SFT) the Mid dataset and original Base SHA256. All actual objective masks are checked independently of the container name. The old legacy path intentionally retains its prior validation semantics.

`post09_mid_packing.py` provides generic offline packing of pre-encoded, all-token conversations, with one-token overlap, BOS targets masked, independent splits, and complete token/mask stream readback before publishing. The stream digest encoding is canonical little-endian uint32; digest values can differ from EXP002 Readiness V2's uint16 stream fingerprints. This utility does not repack the already frozen EXP002 data. It does not implement the source-specific dataset download, language filtering, or normalization workflows. Existing `sft_v1` writers and manifest remain compatible.

## Explicit CLI

Run `python -m Step06_post_training.post08_post_training --help`. Both stage and parent stage are required; scope is `pilot` or `formal`. `--parent-sha256`, `--parent-steps`, `--dataset-sha256`, `--config` bind the expected identities. For Mid → SFT additionally supply `--parent-dataset-sha256` and `--parent-base-sha256`. The parent must be completed and same-scope. Base must be completed on the explicit route. The new task loads only model weights, constructs fresh AdamW, and resumes only within the identical new task. Legacy checkpoints are not rewritten. The generic CLI is a training entry, not formal authorization policy; the external experiment launch workflow must enforce approvals, resource checks, quality gates, and backups.

Example template (replace variables with verified values):

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m Step06_post_training.post08_post_training \
  --stage mid_training --parent-stage base --scope pilot \
  --parent-checkpoint "$BASE" --parent-sha256 "$BASE_SHA" \
  --parent-steps "$BASE_STEPS" --dataset "$MID_DATA" \
  --dataset-sha256 "$MID_SHA" --config "$PILOT_JSON"
```

For SFT choose `--stage sft --parent-stage mid_training`, the completed Mid checkpoint, its SHA256, its budget, its dataset SHA256 and its original Base SHA256. Use separate fresh output directories. JSON configurations are parsed with strict JSON (no YAML scientific-notation ambiguity); YAML remains supported for historical callers.

## Acceptance and release

1. Apply only against checked source hashes on a clean separate Git branch. Review diff, run existing Phase C suite plus `test_phasec03_post_training.py`, then full regression in the project's locked environment. Commit only if accepted.
2. Publish via `Tools/snapshot.py`; preserve the historical training freeze. Cloud re-accept the newly published source with real Base and V2 data, including both 4-step Repeat/Resume pilots.
3. Formal batch shape, license and language review, evaluation baseline and quality gates, backup decision and explicit formal authorization remain separate blockers. Do not start formal EXP002 training based solely on these tests.

Status: implementation candidate; formal training not authorized.
