"""实验编排：解析配置、隔离产物、记录身份，再调用已有训练入口。"""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import platform
import re
import subprocess

import yaml

from Experiment_Settings.config_loader.config_loader import load_experiment, parse_experiment, resolve_training_config
from Experiment_Settings.formal_identity import check_topology, runtime_identity, source_identity
from Step04_training_pipeline.pipeline08_pretrain import run_pretraining
from Step04_training_pipeline.pipeline05_checkpoint import validate_training_output
from Step04_training_pipeline.pipeline09_parallelism.parallel02_runtime import configure_deterministic_runtime


def _name(value):
    # 禁止路径穿越；实验名和 run ID 是单个目录名。
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*', value):
        raise ValueError('Experiment name and run ID must contain only letters, digits, _ or -.')
    return value


def _git_info():
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=root, text=True, stderr=subprocess.DEVNULL)
        return {'commit': commit, 'dirty': bool(status.strip())}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'dirty': None}


def _atomic_write(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text, encoding='utf-8')
    temp.replace(path)


def _verify_formal_readiness(path, name, size, config_sha, budget, deterministic):
    if path is None:
        raise ValueError("Formal training requires --readiness-report.")
    raw = Path(path).read_bytes()
    report = json.loads(raw)
    accepted = report.get("experiments", {})
    if (report.get("status") != "PASS_PENDING_MANUAL_FREEZE"
            or report.get("backup_verified") is not True or report.get("selected_experiment") != name
            or report.get("world_size") != size or set(accepted) != {name}):
        raise ValueError("Readiness report must pass GPU and backup checks for this experiment and world size.")
    result = accepted[name]
    if (result["status"] != "PASS" or result["candidate_config_sha256"] != config_sha
            or result["plan"]["budget"] != budget):
        raise ValueError("Formal config or budget differs from the accepted candidate.")

    check_topology(size)
    source = source_identity()
    if report.get("source_identity") != source:
        raise ValueError("Running source or uv.lock differs from formal readiness.")
    os.environ.setdefault('NVIDIA_TF32_OVERRIDE', '0')
    # 在 CUDA 属性查询之前配置确定性环境。
    if deterministic:
        configure_deterministic_runtime(True)
    runtime = runtime_identity(size)
    if report.get("runtime_identity") != runtime:
        raise ValueError("Running environment differs from formal readiness.")
    return dict(readiness_sha256=hashlib.sha256(raw).hexdigest(), **source, runtime=runtime), result


def run_experiment(config_path, *, mode, run_id, pilot_steps=None, pilot_warmup=0,
                   corpus_dir=None, tokenizer_path=None, output_root=None, device=None,
                   resume=None, dry_run=False, world_size=None, confirm_formal=False, readiness_report=None,
                   stop_after_step=None):
    config_bytes = Path(config_path).read_bytes()
    settings = parse_experiment(config_bytes)
    actual_world = int(os.environ.get('WORLD_SIZE', '1'))
    if world_size is not None and not dry_run:
        raise ValueError('--world-size is only for dry-run; actual training uses torchrun.')
    size = actual_world if world_size is None else world_size
    name = _name(settings['experiment_name'])
    run_id = _name(run_id)
    data = settings.get('data', {})
    corpus = corpus_dir or data.get('corpus_dir')
    tokenizer = tokenizer_path or data.get('tokenizer_path')
    root = output_root or settings.get('output', {}).get('root_dir', 'outputs/experiments')
    run_dir = Path(root).resolve() / name / run_id
    checkpoint_dir = run_dir / 'checkpoints'
    corpus = str(Path(corpus).resolve()) if corpus else None
    tokenizer = str(Path(tokenizer).resolve()) if tokenizer else None
    overrides = {'checkpoint_dir': str(checkpoint_dir), 'tokenizer_path': tokenizer}
    if device is not None:
        overrides['device'] = device
    model, training, plan = resolve_training_config(
        settings, size, mode=mode, pilot_steps=pilot_steps, pilot_warmup=pilot_warmup, **overrides)
    if stop_after_step is not None and (mode != "pilot" or type(stop_after_step) is not int
                                        or not 0 < stop_after_step < training.max_steps):
        raise ValueError("--stop-after-step is only for a Pilot before its planned final step.")
    preparation_dir = data.get('preparation_dir')
    if preparation_dir:
        preparation_dir = str(Path(preparation_dir).resolve())
    workers = data.get('num_workers', 0)
    validation = data.get('use_validation', True)
    if type(workers) is not int or workers < 0 or type(validation) is not bool:
        raise ValueError('data.num_workers must be a nonnegative integer; use_validation must be boolean.')
    resolved = dict(experiment_name=name, run_id=run_id, mode=mode,
                    model=asdict(model), training=asdict(training), world_size=size,
                    data=dict(corpus_dir=corpus, tokenizer_path=tokenizer, num_workers=workers, use_validation=validation),
                    budget=plan, output=dict(run_dir=str(run_dir)))
    if preparation_dir:
        resolved['data']['preparation_dir'] = preparation_dir
    # YAML 的 list 与 dataclass 的 tuple 统一，便于续训比较。
    resolved = json.loads(json.dumps(resolved))
    if dry_run:
        if int(os.environ.get('RANK', '0')) == 0:
            print(yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False))
        return resolved
    formal_identity = None
    accepted = None
    if mode == 'formal':
        if not confirm_formal:
            raise ValueError('Formal training requires --confirm-formal after reviewing readiness.')
        if any(value is not None for value in (corpus_dir, tokenizer_path, output_root, device)):
            raise ValueError('Formal training must use the accepted config without runtime overrides.')
        formal_identity, accepted = _verify_formal_readiness(
            readiness_report, name, size, hashlib.sha256(config_bytes).hexdigest(), plan, training.deterministic)
    elif readiness_report is not None:
        raise ValueError('--readiness-report is for formal training.')
    if not corpus or not tokenizer:
        raise ValueError('Set data.corpus_dir and data.tokenizer_path or pass corresponding CLI options.')
    snapshot = run_dir / 'tokenizer.json'
    if not (Path(tokenizer).is_file() or (resume and snapshot.is_file())) or not (Path(corpus) / '_SUCCESS').is_file():
        raise ValueError('Tokenizer file and prepared Dataset (_SUCCESS) are required.')
    resolved_path = run_dir / 'resolved_config.yaml'
    manifest_path = run_dir / 'experiment_manifest.json'
    resume_path = Path(resume).resolve() if resume else None
    if resume_path is None:
        if run_dir.exists():
            raise FileExistsError(f'Run already exists: {run_dir}; use a new run ID or resume.')
    else:
        if not manifest_path.is_file() or not resolved_path.is_file():
            raise ValueError('Resume requires an existing experiment run with its manifest and resolved config.')
        # 只续训本 Run 最新 checkpoint，避免旧分支遗留更高步数 checkpoint。
        validate_training_output(checkpoint_dir, resume_path, require_local_resume=True)
        previous = load_experiment(resolved_path)
        if previous != resolved:
            raise ValueError('Resolved configuration differs from the existing run; strict resume rejected.')

    # 恢复时优先使用 Run 自己的词表，原始外部文件丢失或覆盖不影响续训。
    if resume_path is not None and snapshot.is_file():
        training = replace(training, tokenizer_path=str(snapshot))
    ready = False

    def record_ready(info):
        nonlocal ready
        # 此时真正的模型、数据、Checkpoint 已完成校验。所有磁盘写入只在 Rank 0。
        if info['tokens_per_step'] != plan['tokens_per_step'] or info['max_steps'] != plan['max_steps']:
            raise ValueError('Resolved budget does not match actual runtime.')
        if validation and not info['validation_enabled']:
            raise ValueError('Requested validation has no usable samples.')
        if info['start_step'] >= training.max_steps:
            raise ValueError('Training already reached its planned max_steps.')
        if accepted is not None:
            pilot = accepted['continuous']
            for key in ('dataset_sha256', 'tokenizer_sha256'):
                if info[key] != pilot[key]:
                    raise ValueError(f'Formal training asset differs from readiness: {key}')
            if info['runtime_policy'] != pilot['runtime_policies'][0]:
                raise ValueError('Training runtime policy differs from formal readiness.')
        session = dict(started_at=datetime.now(timezone.utc).isoformat(),
                       resume_checkpoint=str(resume_path) if resume_path else None,
                       git=_git_info(), python_version=platform.python_version(),
                       platform=platform.platform(), **info)
        if formal_identity is not None:
            session['formal_identity'] = formal_identity
        if resume_path is None:
            manifest = dict(experiment_name=name, run_id=run_id, mode=mode,
                            source_config=str(Path(config_path).resolve()), budget=plan, sessions=[])
        else:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            original = manifest['sessions'][0]
            for key in ('dataset_sha256', 'tokenizer_sha256', 'dp_size', 'model_parameters'):
                if original[key] != info[key]:
                    raise ValueError(f'Experiment identity differs: {key}')
            if original.get('formal_identity') != formal_identity:
                raise ValueError('Formal training identity differs from the original session.')
            if training.deterministic and original.get('runtime_policy') != info['runtime_policy']:
                raise ValueError('Deterministic runtime policy differs from the original session.')
        # 保存实际校验过的字节，避免重新读取到不同版本而静默归档。
        tokenizer_bytes = Path(training.tokenizer_path).read_bytes()
        if hashlib.sha256(tokenizer_bytes).hexdigest() != info['tokenizer_sha256']:
            raise ValueError('Tokenizer changed after runtime validation.')
        if snapshot.exists() and hashlib.sha256(snapshot.read_bytes()).hexdigest() != info['tokenizer_sha256']:
            raise ValueError('Run tokenizer snapshot differs from training identity.')
        if preparation_dir:
            prepared = Path(preparation_dir)
            if not (prepared/'_SUCCESS').is_file():
                raise ValueError('Preparation report is incomplete.')
            stats = json.loads((prepared/'dataset_stats.json').read_text(encoding='utf-8'))
            if (stats['fingerprint_includes_validation'] != info['validation_enabled']
                    or stats['tokenizer_sha256'] != info['tokenizer_sha256']
                    or stats['dataset_sha256'] != info['dataset_sha256']):
                raise ValueError('Prepared data report differs from actual training identity.')
            manifest['preparation_dir'] = preparation_dir

        # 所有输入通过校验后才创建本次 Run，校验失败可以用原 ID 重试。
        if resume_path is None:
            run_dir.mkdir(parents=True, exist_ok=False)
            _atomic_write(resolved_path, yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False))
        if not snapshot.exists():
            temp = snapshot.with_suffix('.json.tmp')
            temp.write_bytes(tokenizer_bytes)
            temp.replace(snapshot)
        session['effective_epochs'] = plan['planned_tokens'] / info['usable_train_tokens']
        session['status'] = 'running'
        manifest['tokenizer_artifact'] = 'tokenizer.json'
        manifest['status'] = 'running'
        manifest['sessions'].append(session)
        _atomic_write(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
        ready = True

    def record_finished(status, error=None):
        if not ready:
            return  # 只有成功创建本次 session 的 Rank 0 能更新状态
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['status'] = status
        manifest['sessions'][-1].update(status=status, ended_at=datetime.now(timezone.utc).isoformat())
        if error:
            manifest['sessions'][-1]['error'] = error
        _atomic_write(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')

    try:
        run_pretraining(model, training, corpus, resume_path=resume_path,
                        num_workers=workers, use_validation=validation,
                        on_ready=record_ready, stop_after_step=stop_after_step,
                        formal_identity=formal_identity, scope=mode)
    except BaseException as exc:
        try:
            record_finished('failed', f'{type(exc).__name__}: {exc}')
        except Exception as record_error:
            exc.add_note(f'Manifest failure recording also failed: {record_error}')
        raise
    else:
        record_finished('paused' if stop_after_step is not None else 'completed')
    return resolved


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--mode', choices=['pilot', 'formal'], required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--pilot-steps', type=int)
    parser.add_argument('--pilot-warmup', type=int, default=0)
    parser.add_argument('--corpus-dir')
    parser.add_argument('--tokenizer-path')
    parser.add_argument('--output-root')
    parser.add_argument('--device')
    parser.add_argument('--resume')
    parser.add_argument('--stop-after-step', type=int)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--world-size', type=int)
    parser.add_argument('--confirm-formal', action='store_true')
    parser.add_argument('--readiness-report', type=Path)
    args = vars(parser.parse_args(argv))
    config_path = args.pop('config')
    run_experiment(config_path, **args)
