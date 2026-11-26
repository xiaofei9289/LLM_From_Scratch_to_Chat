"""一次性迁移 formal_v001：继承 EXP001/002，仅准备 EXP003。Linux，同一数据盘。"""
import argparse
import os
import tempfile
import zipfile
from pathlib import Path

import yaml

from . import workflow08_prepare_formal_corpus as formal
from .workflow05_prepare_experiment_data import file_identity

# 来自用户 20261126_214043 云端证据归档的实际字节哈希。
# 这是针对本次暂停任务的迁移工具，不是任意旧版本的通用迁移器。
LEGACY_ANCHORS = {
    'policy.json': '18cefaf69a536cbfe03768999f7a0b7e8f9b3dc6cc99eab10f377037c46475b7',
    'EXP001_accepted.json': '5631348877f95e19b17ed6aecdfd756209248ca00aa6eb818002bc9fd9c7617d',
    'EXP002_accepted.json': 'fa0adfb6a72e564e0e656686dfac7deef094d0c235b94f158e1d4410de6363b0',
    'raw_corpus_exp003_verified.json': '7c0defe849ce87db6d2aa0c5d6b98f53c0905854d73ec21b13979f03487d9f3a',
}
PROJECT = Path(__file__).resolve().parents[2]
INHERITED = ('EXP001', 'EXP002')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_anchor(path):
    identity = file_identity(path)
    require(identity['sha256'] == LEGACY_ANCHORS[path.name], f'旧证据与归档不一致: {path}')
    return identity


def verify_identity(item):
    require(file_identity(item['path']) == item, f'文件身份不一致: {item["path"]}')
    return Path(item['path'])


def inside(path, directory):
    path = Path(path).resolve()
    require(path.is_relative_to(directory.resolve()), f'产物不在预期运行目录: {path}')
    return path


def templates():
    return {exp: file_identity(PROJECT/'Experiment_Settings/pretraining_configures'/f'{model}.yaml')
            for exp, model in formal.MODELS.items()}


def legacy_inputs(root, old):
    """先验证已归档的信任锚，再重新计算完整 raw 文件哈希。"""
    anchors = {name: verify_anchor(old/name if name != 'raw_corpus_exp003_verified.json'
                                   else root/'reports'/name) for name in LEGACY_ANCHORS}
    policy = formal.read(old/'policy.json')
    require(policy['seed'] == 42 and policy['mini_budgets'] == [5_000_000, 10_000_000]
            and policy['fine_budgets'] == [10_000_000, 20_000_000], '旧抽样策略不一致')
    for exp, item in templates().items():
        require(all(item[k] == policy['templates'][exp][k] for k in ('bytes', 'sha256')),
                f'{exp} 实验模板已变化；停止迁移')
    print('[VERIFY] all 244 raw files (SHA256)', flush=True)
    raw, records = formal.verify_raw(root, 'exp003')
    return anchors, policy, raw, records


def verify_split(result, old, raw_train=None):
    """只使用 accepted 引用的 report，不猜测目录，不重复污染扫描。"""
    reports = [item for item in result['evidence'] if Path(item['path']).name == 'split_report.json']
    require(len(reports) == 1, '缺少唯一 split_report')
    report_path = inside(verify_identity(reports[0]), old)
    report = formal.read(report_path)
    splits = ('train', *formal.EVAL) if raw_train is None else tuple(formal.EVAL)
    require(set(report['files']) == set(splits), 'Split 文件集合不一致')
    files = {}
    for split in splits:
        path = inside(verify_identity(report['files'][split]), old)
        require(path == report_path.parent/f'{split}.jsonl', 'Split 文件路径不一致')
        files[split] = path
    if raw_train is None:
        require(report['seed'] == 42 and report['ratios'] == [.99, .005, .0025, .0025], 'MiniMind split 规则变化')
        train = [files.pop('train')]
    else:
        require(len(raw_train) == 240 and [Path(row['path']) for row in report['train']] == raw_train,
                'FineWeb split 未覆盖固定顺序的全部 240 train shards')
        train = raw_train
    return train, files, report_path


def verify_result(marker, owner, exp, train, held, records, report):
    """复用 Workflow07 的真实 Dataset / Source / Tokenizer 指纹校验。"""
    from .workflow07_check_cloud_readiness import check_plan

    result = formal.read(marker)
    require(result['experiment'] == exp and result['formal_training_frozen'] is False, 'Accepted 身份不一致')
    require(result['raw_records'] == records, f'{exp} raw provenance 不一致')
    prepared = inside(result['prepared_dir'], owner)
    config = inside(result['prepared_config'], prepared)
    require(config == prepared/'prepared_experiment.yaml', 'Prepared config 路径不一致')
    expected = [report, prepared.parent/'tokenizer_trials.json', prepared.parent/'input.yaml', config,
                prepared/'dataset_stats.json', prepared/'corpus_audit.json', prepared/'source_manifest.json']
    require([Path(item['path']) for item in result['evidence']] == expected, 'Accepted 证据清单不一致')
    for item in result['evidence']:
        verify_identity(item)
    settings = yaml.safe_load(config.read_text(encoding='utf-8'))
    require(Path(settings['data']['corpus_dir']) == prepared/'dataset'
            and Path(settings['data']['tokenizer_path']) == prepared/'tokenizer.json', 'Dataset / Tokenizer 路径不一致')
    sources = formal.read(prepared/'source_manifest.json')
    require(sources['resolved_train_files'] == [str(p) for p in train]
            and sources['resolved_val_files'] == [str(held['validation'])]
            and sources['resolved_benchmark_files'] == [str(held[s]) for s in ('calibration', 'test')], '训练/评估源或顺序变化')
    require([item['path'] for item in sources['files']] == [str(p) for p in [*train, *held.values()]], 'Source manifest 清单变化')
    stats = formal.read(prepared/'dataset_stats.json')
    require(stats == result['stats'], 'Accepted 与 Dataset Stats 不一致')
    audit = formal.read(prepared/'corpus_audit.json')
    require(not audit['val_benchmark_overlap'] and not audit['splits']['benchmark']['duplicate_documents'], '评估集重合')
    trials = formal.read(prepared.parent/'tokenizer_trials.json')
    require(trials['selected'] == result['selected_tokenizer']
            and stats['tokenizer_sha256'] == trials['selected']['tokenizer']['sha256'], 'Tokenizer 选择证据不一致')
    # 真实文件验证：check_plan 重新哈希所有源文件和完整 Dataset，检查 _SUCCESS、模型词表和索引配置。
    plan = check_plan(config, 4)
    stable = ('budget', 'model_parameters', 'usable_train_tokens', 'effective_epochs',
              'checkpoint_peak_estimate_bytes', 'tokenizer_sha256', 'benchmark_audit_scope')
    require(all(plan[k] == result['plan'][k] for k in stable), f'{exp} 训练候选计划变化')
    print(f'[VERIFIED] {exp}: {stats["train"]["tokens"]:,} train tokens', flush=True)
    return result


def verify_legacy(root, old):
    anchors, policy, raw, records = legacy_inputs(root, old)
    fine_train = [raw[f'shard_{i:05d}.parquet'] for i in range(240)]
    mini_records = [r for r in records if r['candidate_role'] == 'unsplit']
    fine_records = [r for r in records if r['candidate_role'] != 'unsplit']
    mini_train, mini_held, mini_report = verify_split(formal.read(old/'EXP001_accepted.json'), old)
    train, held, report = verify_split(formal.read(old/'EXP002_accepted.json'), old, fine_train)
    results = {
        'EXP001': verify_result(old/'EXP001_accepted.json', old, 'EXP001', mini_train, mini_held, mini_records, mini_report),
        'EXP002': verify_result(old/'EXP002_accepted.json', old, 'EXP002', train[:80], held, fine_records, report),
    }
    return anchors, policy, results, train, held, fine_records, report


def migration_policy(root, run, anchors, legacy, options):
    # 固定本次运行代码；不覆盖旧 policy，不混用 workflow08 的 run id。
    paths = [PROJECT/'uv.lock', PROJECT/'pyproject.toml', PROJECT/'download_formal_corpus.sh']
    for folder in ('Step00_corpus', 'Step01_tokenizer', 'Step02_data', 'Step03_model',
                   'Step04_training_pipeline', 'Experiment_Settings/config_loader', 'Workflows'):
        paths.extend(sorted((PROJECT/folder).rglob('*.py')))
    return dict(schema='workflow10_legacy_resume_v1', source_run=str(root/'formal_preparation/formal_v001'),
                target_run=str(run), legacy_anchors=anchors, seed=legacy['seed'], fine_budgets=legacy['fine_budgets'],
                parallel={**options, 'shard_cache_dir': str(options['shard_cache_dir'])},
                templates=templates(), scripts=[file_identity(p) for p in paths])


def bind_policy(run, policy, *, check_only=False):
    marker = run/'policy.json'
    if marker.exists():
        require(formal.read(marker) == policy, '新 Run Policy 变化；不要覆盖，请检查源码/参数或选择新 Run ID')
    else:
        require(not run.exists() or not any(run.iterdir()), '目标目录非空且没有 Workflow10 Policy')
        if not check_only:
            run.mkdir(parents=True, exist_ok=True)
            formal.dump(marker, policy)


def inherit_markers(run, results, *, check_only=False):
    for exp in INHERITED:
        marker = run/f'{exp}_accepted.json'
        if marker.exists():
            require(formal.read(marker) == results[exp], f'{exp} 继承标记变化')
        elif not check_only:
            formal.dump(marker, results[exp])


def finish(run, results, provenance):
    """轻量归档，不复制原始语料或大型 Dataset。最后发布 summary。"""
    formal.dump(run/'migration_report.json', provenance)
    archive = run/'tokenizers_and_reports.zip'
    tmp = archive.with_suffix('.zip.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for name in ('policy.json', 'migration_report.json'):
            z.write(run/name, name)
        for exp, result in results.items():
            z.write(run/f'{exp}_accepted.json', f'{exp}/accepted.json')
            z.write(Path(result['prepared_dir'])/'tokenizer.json', f'{exp}/tokenizer.json')
            for item in result['evidence']:
                path = Path(item['path'])
                z.write(path, f'{exp}/{path.name}')
    tmp.replace(archive)
    formal.dump(run/'final_summary.json', results)


def resume(root, run, options, *, check_only=False):
    old = root/'formal_preparation/formal_v001'
    anchors, legacy, results, train, held, records, report = verify_legacy(root, old)
    policy = migration_policy(root, run, anchors, legacy, options)
    bind_policy(run, policy, check_only=check_only)
    inherit_markers(run, results, check_only=check_only)
    marker = run/'EXP003_accepted.json'
    if check_only:
        if marker.exists():
            verify_result(marker, run, 'EXP003', train, held, records, report)
        print('PASS: legacy artifacts verified; no data preparation started.', flush=True)
        return
    if not marker.exists():
        print('[RESUME] prepare EXP003 only; reuse verified FineWeb split', flush=True)
        formal.prepare_one(root, run, 'EXP003', train, held, records, report, legacy['fine_budgets'], **options)
        # 长时间建库后再次核对旧产物和 raw，避免中途变化。
        anchors2, legacy2, results2, train2, held2, records2, report2 = verify_legacy(root, old)
        require((anchors2, legacy2, results2, train2, held2, records2, report2) ==
                (anchors, legacy, results, train, held, records, report), '迁移期间旧产物变化')
    results['EXP003'] = verify_result(marker, run, 'EXP003', train, held, records, report)
    require(migration_policy(root, run, anchors, legacy, options) == policy, '运行期间源码或配置变化')
    inherit_markers(run, results)
    finish(run, results, dict(source_run=str(old), target_run=str(run), inherited=list(INHERITED),
                              legacy_anchors=anchors, fineweb_split=file_identity(report),
                              prepared_dirs={e:r['prepared_dir'] for e,r in results.items()},
                              raw_files=len(records)+1, scope='data preparation only; inherited paths remain in formal_v001',
                              formal_training_frozen=False))
    print(f'PASS: all three accepted; no GPT training. {run}/final_summary.json', flush=True)


def main(argv=None):
    import fcntl  # 此次迁移仅用于 Linux 云服务器；与原 bash flock 使用同一把锁。
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', default='formal_v002')
    p.add_argument('--check-only', action='store_true')
    for name, default in [('audit-workers', 7), ('encoding-workers', 7), ('encoding-threads', 8), ('sampling-workers', 8)]:
        p.add_argument('--'+name, type=int, default=default)
    args = p.parse_args(argv)
    counts = {k: getattr(args, k) for k in ('audit_workers', 'encoding_workers', 'encoding_threads', 'sampling_workers')}
    if min(counts.values()) < 1 or not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in ('.', '..', 'formal_v001'):
        p.error('需要正数 worker/thread 和不同于 formal_v001 的合法 run id')
    os.chdir(PROJECT)
    root = Path(os.environ.get('LLM_CORPUS_ROOT', '/root/rivermind-data/llm_experiments')).resolve(strict=True)
    run = root/'formal_preparation'/args.run_id
    require(run.resolve() == run, '拒绝使用符号链接运行目录')
    with (root/'.formal_data_preparation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('另一个正式数据准备任务仍在运行')
        if not args.check_only:
            temp = root/'tmp'
            temp.mkdir(exist_ok=True)
            os.environ['TMPDIR'] = str(temp)
            tempfile.tempdir = str(temp)
        resume(root, run, {**counts, 'shard_cache_dir': run/'shard_cache'}, check_only=args.check_only)


if __name__ == '__main__':
    main()
