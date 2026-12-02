"""检查同 Prompt 的批量输出，并报告单样本与批量吞吐。"""
from statistics import median
from time import perf_counter

from .workflow01_verify_loading import inference_parser, load_engine


def main():
    parser = inference_parser(__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    engine = load_engine(args)
    options = dict(greedy=True, include_prompt=False)
    expected = engine.generate(args.prompt, **options)
    for samples in (1, 2, 4):
        elapsed = []
        for _ in range(args.repeats):
            started = perf_counter()
            output = engine.generate_batch(args.prompt, samples, **options)
            elapsed.append(perf_counter() - started)
            assert output == [expected] * samples
        print(f"PASS — batch={samples}, {samples * args.max_new_tokens / median(elapsed):.1f} tokens/s")


if __name__ == "__main__":
    main()
