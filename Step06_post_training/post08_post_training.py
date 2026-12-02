"""Generic explicit-stage CLI; no training-loop duplication."""
import argparse
from .post06_sft_train import load_training_config, run_post_training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("mid_training", "sft"), required=True)
    p.add_argument("--parent-stage", choices=("base", "mid_training"), required=True)
    p.add_argument("--scope", choices=("pilot", "formal"), required=True)
    for name in ("parent-checkpoint", "parent-sha256", "dataset", "dataset-sha256", "config"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--parent-steps", type=int, required=True)
    p.add_argument("--parent-dataset-sha256")
    p.add_argument("--parent-base-sha256")
    p.add_argument("--resume")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--stop-after-step", type=int)
    args = p.parse_args()
    run_post_training(args.parent_checkpoint, args.dataset, load_training_config(args.config),
        stage=args.stage, parent_stage=args.parent_stage, scope=args.scope,
        parent_sha256=args.parent_sha256, parent_steps=args.parent_steps,
        dataset_sha256=args.dataset_sha256, parent_dataset_sha256=args.parent_dataset_sha256,
        parent_base_sha256=args.parent_base_sha256, resume_path=args.resume,
        num_workers=args.num_workers, stop_after_step=args.stop_after_step)


if __name__ == "__main__":
    main()
