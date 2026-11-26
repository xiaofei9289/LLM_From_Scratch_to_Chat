#!/usr/bin/env python3
"""DP01–DP05 acceptance runner. Run from an isolated patched project root.
uv run --no-sync python verify_dp_p0_p1.py [--quick | --config ... --tokenizer ...]
"""
import argparse
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

TEST = 'Test/test_phase_B/test_phaseb11_parallel_data_preparation.py'
WORKFLOW = 'Workflows.Phase_B_Base_Model_Scaling.workflow09_benchmark_data_preparation'
REQUIRED = [TEST, 'pyproject.toml', 'uv.lock',
            'Step00_corpus/corpus04_parallel_audit.py',
            'Step02_data/data08_parallel_encoding.py',
            'Workflows/Phase_B_Base_Model_Scaling/workflow09_benchmark_data_preparation.py']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true', help='Only run the DP-specific tests')
    p.add_argument('--config', type=Path, help='Existing prepared_experiment.yaml (optional benchmark)')
    p.add_argument('--tokenizer', type=Path, help='Existing tokenizer.json (optional benchmark)')
    p.add_argument('--max-train-shards', type=int, default=8)
    p.add_argument('--profiles', nargs='+', default=['1x8', '4x4', '7x4'])
    p.add_argument('--report-dir', type=Path, default=Path('outputs/verification/dp_p0_p1'))
    args = p.parse_args()
    if bool(args.config) != bool(args.tokenizer):
        p.error('--config and --tokenizer must be supplied together')
    if args.quick and args.config:
        p.error('--quick cannot be combined with the benchmark')
    if args.max_train_shards < 1 or args.profiles[0] != '1x8':
        p.error('Use a positive shard count and start profiles with 1x8')
    for profile in args.profiles:
        try:
            w, t = map(int, profile.split('x'))
            if min(w, t) < 1:
                raise ValueError
        except ValueError:
            p.error(f'Invalid profile: {profile}')
    missing = [x for x in REQUIRED if not Path(x).is_file()]
    if missing:
        p.error('Run from the patched project root; missing: ' + ', '.join(missing))
    if args.config and not all(x.is_file() for x in (args.config, args.tokenizer)):
        p.error('Prepared config or tokenizer not found')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    report = (args.report_dir / stamp).resolve()
    report.mkdir(parents=True, exist_ok=False)
    results = {'python': sys.version, 'project_root': str(Path.cwd()), 'steps': {}, 'status': 'INCOMPLETE'}
    log = (report / 'verification.log').open('w', encoding='utf-8')

    def emit(message):
        print(message, flush=True)
        log.write(message + '\n')
        log.flush()

    def run(name, command):
        emit('\n=== ' + name + ' ===')
        emit(subprocess.list2cmdline([str(x) for x in command]))
        with subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as proc:
            for line in proc.stdout:
                emit(line.rstrip('\n'))
            code = proc.wait()
        results['steps'][name] = {'exit_code': code}
        if code:
            raise RuntimeError(f'{name} failed (exit {code})')

    def pytest_check(name, target, strict=False):
        xml = report / (name + '.xml')
        run(name, [sys.executable, '-u', '-m', 'pytest', target,
                   '-v' if strict else '-q', '-ra', '--junitxml', xml])
        cases = list(ET.parse(xml).iter('testcase'))
        counts = {k: sum(c.find(k) is not None for c in cases) for k in ('failure', 'error', 'skipped')}
        counts['total'] = len(cases)
        counts['passed'] = len(cases) - sum(counts[k] for k in ('failure', 'error', 'skipped'))
        results['steps'][name].update(counts)
        emit(f'{name}: {counts}')
        if not cases or counts['failure'] or counts['error']:
            raise RuntimeError(f'{name} has no tests or has failures/errors')
        if strict and (counts['passed'] < 9 or counts['skipped']):
            raise RuntimeError('DP acceptance requires at least 9 passed and zero skipped')
        if not strict and counts['skipped']:
            emit('NOTE: full-suite skips require review in the log; not a blanket acceptance.')

    exit_code = 1
    try:
        emit('DP01–DP05 acceptance; no full corpus preparation or model training.')
        emit('Report: ' + str(report))
        run('lock_check', ['uv', 'lock', '--check'])
        emit('\n=== dependency_check ===')
        versions = {}
        for name in ('pytest', 'numpy', 'torch', 'tiktoken', 'pyarrow'):
            mod = importlib.import_module(name)
            versions[name] = str(getattr(mod, '__version__', 'import OK'))
            emit(f'{name}: {versions[name]}')
        results['steps']['dependency_check'] = versions
        pytest_check('dp_tests', TEST, strict=True)
        if not args.quick:
            pytest_check('full_regression', 'Test')
        if args.config:
            run('benchmark', [sys.executable, '-u', '-m', WORKFLOW,
                              '--config', args.config.resolve(), '--tokenizer', args.tokenizer.resolve(),
                              '--output-dir', report / 'benchmark', '--max-train-shards', args.max_train_shards,
                              '--profiles', *args.profiles])
            rows = json.loads((report / 'benchmark/data_preparation_benchmark.json').read_text(encoding='utf-8'))
            if len(rows) != len(args.profiles):
                raise RuntimeError('Incomplete benchmark results')
            emit('Benchmark profiles (speedup relative to serial):')
            for row in rows:
                emit(f"{row['workers']}x{row['threads']}: {row['speedup']:.3f}x; {row['tokens_per_second']:.1f} tokens/s")
        results['status'] = 'PASS_REQUESTED_CHECKS'
        exit_code = 0
        emit('\nPASS: requested checks completed.')
        if args.quick:
            emit('Full regression and performance benchmark NOT run.')
        elif not args.config:
            emit('Performance benchmark NOT run; no speedup claim.')
    except KeyboardInterrupt:
        results['status'] = 'INTERRUPTED'
        exit_code = 130
        emit('\nINTERRUPTED')
    except Exception as exc:
        results['status'] = 'FAIL'
        results['error'] = str(exc)
        emit('\nFAIL: ' + str(exc))
    finally:
        (report / 'summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        emit('Saved report: ' + str(report))
        log.close()
    return exit_code


if __name__ == '__main__':
    sys.exit(main())
