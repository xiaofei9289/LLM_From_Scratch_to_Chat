"""检查相同 seed 下完整生成和增量 UTF-8 的输出。"""
from time import perf_counter

from .workflow01_verify_loading import inference_parser, load_engine


def main():
    args = inference_parser(__doc__).parse_args()
    engine = load_engine(args)
    options = dict(seed=42, top_k=20, include_prompt=False)
    expected = engine.generate(args.prompt, **options)
    started = perf_counter()
    stream = engine.stream(args.prompt, **options)
    first = next(stream, "")
    first_seconds = perf_counter() - started
    actual = first + "".join(stream)
    assert actual == expected
    print(f"PASS — streamed text matches full output, first text in {first_seconds:.3f}s")
    print(actual)


if __name__ == "__main__":
    main()
