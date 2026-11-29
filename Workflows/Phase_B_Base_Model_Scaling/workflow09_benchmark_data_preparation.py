"""固定语料与词表，对照串行和多进程数据准备；不训练 GPT，也不复用分片缓存。"""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from .workflow05_prepare_experiment_data import audit_corpus, file_identity


def profile(value):
    try:
        workers, threads = map(int, value.split('x'))
        if min(workers, threads) < 1:
            raise ValueError
        return workers, threads
    except ValueError:
        raise argparse.ArgumentTypeError('Expected positive WORKERSxTHREADS, e.g. 4x8') from None


def run_worker(args):
    from Experiment_Settings.config_loader.config_loader import load_experiment, build_model_config
    from Step00_corpus.corpus00_config import SourceConfig
    from Step00_corpus.corpus01_sources import resolve_sources, get_source_files
    from Step02_data.data00_config import DataConfig
    from Step02_data.data07_prepare_dataset import prepare_dataset
    from Step02_data.data03_indexed_corpus import IndexedTokenCorpus
    from Step04_training_pipeline.pipeline05_checkpoint import dataset_fingerprint
    import hashlib
    settings = load_experiment(args.config)
    prep = settings['preparation']
    source = SourceConfig(**prep['source'])
    sources = resolve_sources(source)
    if sources.val_files is None or prep.get('train_limit') is not None or prep.get('val_limit') is not None:
        raise ValueError('Benchmark requires explicit unlimited train/val sources')
    sources = replace(sources, train_files=sources.train_files[:args.max_train_shards])
    benchmark = tuple(p for item in prep.get('benchmark_sources', [])
                      for p in get_source_files(item, storage_dir=Path(source.download_dir)/'benchmark', download=source.download))
    paths = list(dict.fromkeys([*sources.train_files, *sources.val_files, *benchmark, Path(args.tokenizer)]))
    before = [file_identity(p) for p in paths]
    workers, threads = args.profiles[0]
    model = build_model_config(settings)
    with TemporaryDirectory(prefix='data_benchmark_', dir=args.output_dir) as temp:
        start = time.perf_counter()
        audit = audit_corpus(sources, benchmark_files=benchmark, workers=workers)
        audit_seconds = time.perf_counter()-start
        dataset = Path(temp)/'dataset'
        start = time.perf_counter()
        timings = prepare_dataset(DataConfig(context_length=model.context_length, output_dir=dataset,
                         tokenizer_path=args.tokenizer, encoding_workers=workers, encoding_threads=threads), sources=sources)
        dataset_seconds = time.perf_counter()-start
        train = IndexedTokenCorpus(dataset/'train')
        val = IndexedTokenCorpus(dataset/'val')
        documents, tokens = train.num_documents+val.num_documents, train.num_tokens+val.num_tokens
        del train, val
        fingerprint = dataset_fingerprint(dataset, include_validation=(dataset/'indices/val_shuffle_idx.npy').is_file())
        # Even if validation indices are absent, include all actual files in the byte-level comparison.
        files = {str(p.relative_to(dataset)): file_identity(p)['sha256'] for p in sorted(dataset.rglob('*')) if p.is_file()}
    if before != [file_identity(p) for p in paths]:
        raise ValueError('Benchmark input changed')
    row = dict(workers=workers, threads=threads, train_shards=len(sources.train_files),
               audit_seconds=audit_seconds, dataset_seconds=dataset_seconds, **timings,
               documents=documents, tokens=tokens, documents_per_second=documents/dataset_seconds,
               tokens_per_second=tokens/dataset_seconds, dataset_sha256=fingerprint,
               audit_sha256=hashlib.sha256(json.dumps(audit, sort_keys=True).encode()).hexdigest(),
               files=files, input_files=before)
    try:
        import resource
        factor = 1 if sys.platform == 'darwin' else 1024
        for label, who in [('parent', resource.RUSAGE_SELF), ('child_max', resource.RUSAGE_CHILDREN)]:
            usage = resource.getrusage(who)
            row[label+'_peak_rss_bytes'] = usage.ru_maxrss*factor
            row[label+'_cpu_seconds'] = usage.ru_utime+usage.ru_stime
    except ImportError:
        pass
    Path(args.worker_result).write_text(json.dumps(row, indent=2), encoding='utf-8')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, help='Prepared config with resolved sources')
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--output-dir', required=True, type=Path)
    p.add_argument('--max-train-shards', type=int, default=8)
    p.add_argument('--profiles', nargs='+', type=profile, default=[(1,8),(4,8),(7,8),(14,4),(28,2)])
    p.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.max_train_shards < 1:
        p.error('max-train-shards must be positive')
    args.output_dir = args.output_dir.resolve()
    if args.worker_result:
        return run_worker(args)
    if args.profiles[0] != (1,8):
        p.error('First profile must be serial 1x8')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for i,(workers,threads) in enumerate(args.profiles):
        result = args.output_dir/f'profile_{i}.json'
        subprocess.run([sys.executable,'-u','-m','Workflows.Phase_B_Base_Model_Scaling.workflow09_benchmark_data_preparation',
                        '--config',args.config,'--tokenizer',args.tokenizer,'--output-dir',str(args.output_dir),
                        '--max-train-shards',str(args.max_train_shards),'--profiles',f'{workers}x{threads}',
                        '--worker-result',str(result)], check=True)
        row = json.loads(result.read_text(encoding='utf-8'))
        if rows and any(row[k]!=rows[0][k] for k in ('dataset_sha256','audit_sha256','files','input_files')):
            raise ValueError(f'Profile {workers}x{threads} differs from serial baseline; inspect {result}')
        row['speedup'] = (rows[0]['audit_seconds']+rows[0]['dataset_seconds'])/(row['audit_seconds']+row['dataset_seconds']) if rows else 1.0
        rows.append(row)
    (args.output_dir/'data_preparation_benchmark.json').write_text(json.dumps(rows,indent=2), encoding='utf-8')
    scalar = [{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in rows]
    with (args.output_dir/'data_preparation_benchmark.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(scalar[0])); writer.writeheader(); writer.writerows(scalar)
    print('PASS: all profiles match serial corpus and index bytes; timing results:', args.output_dir)


if __name__ == '__main__':
    main()
