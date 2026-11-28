"""一次性 Chat 功能验收；可选真实 SFT 权重集成，不执行训练。"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]

# 轻量 smoke cases，不是正式质量 benchmark。
SMOKE_CASES = [
    {"messages": [{"role": "user", "content": "你好，请简单介绍你自己。"}]},
    {"messages": [{"role": "user", "content": "我叫小明。"},
                  {"role": "assistant", "content": "你好，小明。"},
                  {"role": "user", "content": "我叫什么名字？"}]},
    {"system": "请简短回答。", "user_turns": ["我喜欢苹果。", "我喜欢什么？"]},
]


def run_logged(command, log, env=None):
    with log.open("w", encoding="utf-8") as file:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT)
    print(log.read_text(encoding="utf-8"), end="", flush=True)
    process.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--expected-step", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--output-root", type=Path, default=ROOT / "Verification_Evidence/Phase_D_Chat")
    args = parser.parse_args()
    if bool(args.checkpoint) != bool(args.tokenizer):
        parser.error("--checkpoint and --tokenizer must be supplied together")
    if (args.prompts is not None or args.expected_step is not None) and args.checkpoint is None:
        parser.error("--prompts and --expected-step require --checkpoint")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be positive")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.output_root.resolve() / stamp
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "FAILED", "python": sys.version, "tests": "pending",
              "real_model": "not_requested", "quality_evaluation": "separate_verifiable_protocol_v2"}
    try:
        # 本地功能回归固定 CPU，避免占用正式训练 GPU。
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        # 使用当前项目环境，不自动下载依赖或同步 lock。
        run_logged([sys.executable, "-m", "pytest", "Test/test_phase_C", "Test/test_phase_D", "-q",
                    "--junitxml", str(out / "pytest.xml")], out / "pytest.log", env)
        suite = ET.parse(out / "pytest.xml").getroot()
        totals = {key: sum(int(item.get(key, 0)) for item in suite.iter("testsuite"))
                  for key in ("tests", "failures", "errors", "skipped")}
        totals["passed"] = totals["tests"] - totals["failures"] - totals["errors"] - totals["skipped"]
        report["tests"] = totals
        report["status"] = "D01_D05_LOCAL_PASS_D06_PENDING"
        if args.checkpoint is not None:
            report["status"] = "FAILED"
            report["real_model"] = "pending"
            if args.prompts is None:
                prompts = out / "smoke_prompts.jsonl"
                prompts.write_text("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in SMOKE_CASES), encoding="utf-8")
            else:
                prompts = args.prompts.resolve()
            generated = out / "chat_generation.json"
            run_logged([sys.executable, "-m", "Step07_chat.chat03_evaluate",
                        "--checkpoint", str(args.checkpoint.resolve()), "--tokenizer", str(args.tokenizer.resolve()),
                        "--prompts", str(prompts), "--output", str(generated), "--device", args.device,
                        "--max-new-tokens", str(args.max_new_tokens)], out / "chat_generation.log")
            result = json.loads(generated.read_text(encoding="utf-8"))
            if not result["generations"]:
                raise ValueError("No generation cases evaluated")
            if args.expected_step is not None and result["checkpoint_step"] != args.expected_step:
                raise ValueError("Checkpoint step does not match --expected-step")
            report["real_model"] = {"checkpoint_step": result["checkpoint_step"],
                                    "checkpoint_sha256": result["checkpoint_sha256"],
                                    "tokenizer_sha256": result["tokenizer_sha256"],
                                    "cases": len(result["generations"]),
                                    "expected_step": args.expected_step}
            report["status"] = "D_CHAT_INTERFACE_SMOKE_PASS_AUTOMATED_EVALUATION_PENDING"
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(f"{report['status']}\nEvidence: {out}", flush=True)


if __name__ == "__main__":
    main()
