"""B07-B 单实验验收（每次明确指定一个实验）。只验证/生成候选配置，不下载数据、不启动正式训练。"""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import signal
from datetime import datetime, timezone
import re
import subprocess
import sys

import yaml

from Experiment_Settings.formal_identity import runtime_identity, source_identity

ROOT = Path(__file__).resolve().parents[2]
MODULE = 'Workflows.Phase_B_Base_Model_Scaling.'
DEFAULT_CONFIG = ROOT / 'Experiment_Settings/pretraining_configures/final_training_readiness.yaml'
EXPERIMENTS = ('EXP001', 'EXP002', 'EXP003')
OPTIMIZATIONS = ('fused_adamw', 'compile_model')


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def write_yaml(path, value):
    Path(path).write_text(yaml.safe_dump(value, allow_unicode=True, sort_keys=False), encoding='utf-8')


def relative_path(value):
    p = PurePosixPath(value)
    if not value or p.is_absolute() or '..' in p.parts or '\\' in value or str(p) != value or value == '.':
        raise ValueError(f'Unsafe inventory path: {value}')
    return p


def local_path(root, relative):
    root = Path(root).resolve()
    p = root.joinpath(*relative_path(relative).parts)
    if not p.resolve().is_relative_to(root):
        raise ValueError(f'Path escapes data root: {p}')
    return p


def validate_inventory(inventory):
    files = inventory['files']
    names = set()
    total = 0
    for item in files:
        name = str(relative_path(item['path']))
        if name in names or type(item['bytes']) is not int or item['bytes'] < 0 or not re.fullmatch('[0-9a-f]{64}', item['sha256']):
            raise ValueError(f'Invalid inventory record: {name}')
        names.add(name)
        total += item['bytes']
    if not files or len(files) != inventory['file_count'] or total != inventory['total_bytes']:
        raise ValueError('Inventory count or total size mismatch.')
    return names


def inventory_digest(inventory):
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def load_inventory(path):
    inventory = read_json(path)
    validate_inventory(inventory)
    relative_path(inventory['prepared_run'])
    return inventory


def accepted_marker(root, inventory, experiment):
    return local_path(root, f"{inventory['prepared_run']}/{experiment}_accepted.json")


def freeze_inventory(data_root, prepared_run):
    """记录当次已验收语料、词表、索引和准备证据的实际字节。"""
    root = Path(data_root).resolve()
    run = Path(prepared_run).resolve()
    relative_run = run.relative_to(root).as_posix()
    files = set()
    for marker in sorted(run.glob('EXP*_accepted.json')):
        accepted = read_json(marker)
        prepared = Path(accepted['prepared_dir'])
        if accepted['experiment'] not in EXPERIMENTS or not (prepared / '_SUCCESS').is_file():
            raise ValueError(f'Incomplete preparation: {marker}')
        files.add(marker)
        files.update(path for path in prepared.rglob('*') if path.is_file())
        files.update(Path(record['path']) for record in [*accepted['raw_records'], *accepted['evidence']])
        source_manifest = read_json(prepared / 'source_manifest.json')
        files.update(Path(record['path']) for record in source_manifest['files'])
    records = [dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=sha256(path))
               for path in sorted({file.resolve() for file in files})]
    inventory = dict(source_root=str(root), prepared_run=relative_run, files=records,
                     file_count=len(records), total_bytes=sum(record['bytes'] for record in records))
    validate_inventory(inventory)
    return inventory


def verify_inventory(inventory, root):
    validate_inventory(inventory)
    for item in inventory['files']:
        p = local_path(root, item['path'])
        if not p.is_file() or p.stat().st_size != item['bytes'] or sha256(p) != item['sha256']:
            raise ValueError(f'Missing or damaged file: {p}')
    return dict(status='PASS', inventory_sha256=inventory_digest(inventory), root=str(Path(root).resolve()),
                hostname=platform.node(), verified_utc=datetime.now(timezone.utc).isoformat(), file_count=inventory['file_count'], total_bytes=inventory['total_bytes'])


def check_backup_receipt(receipt, inventory, target):
    expected = dict(status='PASS', inventory_sha256=inventory_digest(inventory),
                    file_count=inventory['file_count'], total_bytes=inventory['total_bytes'])
    if any(receipt.get(k) != v for k, v in expected.items()) or not receipt.get('hostname') or not receipt.get('root'):
        raise ValueError('Independent backup verification receipt does not match inventory.')
    if receipt['hostname'] == platform.node():
        backup, target = Path(receipt['root']).resolve(), Path(target).resolve()
        if backup.is_relative_to(target) or target.is_relative_to(backup):
            raise ValueError('Backup and target roots must not overlap.')
        # 同机备份必须仍可读取并实际验收；异机凭历史验收报告 + 用户确认。
        verify_inventory(inventory, backup)


def map_source(path, inventory, root):
    relative = PurePosixPath(path).relative_to(PurePosixPath(inventory['source_root']))
    return local_path(root, str(relative))


def rebind(value, inventory, root):
    """仅生成新 YAML 中的路径；不修改原始 accepted/manifest/prepared YAML。"""
    if isinstance(value, dict):
        return {k: rebind(v, inventory, root) for k, v in value.items()}
    if isinstance(value, list):
        return [rebind(v, inventory, root) for v in value]
    if isinstance(value, str) and (value == inventory['source_root'] or value.startswith(inventory['source_root'] + '/')):
        return str(Path(root).resolve()) if value == inventory['source_root'] else str(map_source(value, inventory, root))
    return value


def load_prepared(exp, inventory, root, world_size, output_root):
    marker = accepted_marker(root, inventory, exp)
    accepted = read_json(marker)
    if accepted['experiment'] != exp:
        raise ValueError('Accepted experiment identity mismatch.')
    config = map_source(accepted['prepared_config'], inventory, root)
    settings = rebind(yaml.safe_load(config.read_text(encoding='utf-8')), inventory, root)
    # 更换 DP 数量时保持原 global batch，不静默改变训练 token 预算。
    global_batch = accepted['plan']['budget']['global_batch_size']
    original_micro = settings['training']['micro_batch_size']
    if global_batch % world_size:
        raise ValueError(f'{exp}: global batch {global_batch} is not divisible by DP={world_size}.')
    micro = next(m for m in range(min(original_micro, global_batch//world_size), 0, -1)
                 if global_batch % (m * world_size) == 0)
    settings['budget']['world_size'] = world_size
    settings['training'].update(micro_batch_size=micro, gradient_accumulation_steps=global_batch//(micro*world_size),
                                precision='bf16', device='cuda',
                                **dict.fromkeys(OPTIMIZATIONS, False))
    settings['output']['root_dir'] = str(output_root)
    return settings, accepted, str(config)


def candidate_batches(global_batch, world_size, values, original):
    return sorted({m for m in [*values, original] if type(m) is int and m > 0 and global_batch % (world_size*m) == 0})


def select_best(candidates, memory_bytes, fraction):
    usable = [r for r in candidates if r.get('status') == 'PASS' and
              0 < r['peak_reserved_bytes'] <= memory_bytes*fraction and
              math.isfinite(r['tokens_per_s']) and r['tokens_per_s'] > 0]
    if not usable:
        raise RuntimeError('No valid performance candidate within memory headroom.')
    return max(usable, key=lambda r: r['tokens_per_s'])


def top_candidates(candidates, memory, fraction):
    usable = [row for row in candidates if row.get('status') == 'PASS' and
              0 < row['peak_reserved_bytes'] <= memory * fraction and
              math.isfinite(row['tokens_per_s']) and row['tokens_per_s'] > 0]
    return sorted(usable, key=lambda row: row['tokens_per_s'], reverse=True)[:2]


def select_final(candidates, memory, fraction):
    best = select_best(candidates, memory, fraction)
    # 性能差异不足 5% 时，优先少开优化开关；不放宽显存限制。
    near = [row for row in top_candidates(candidates, memory, fraction)
            if row['tokens_per_s'] >= .95 * best['tokens_per_s']]
    return min(near, key=lambda row: (len(row['optimize']), -row['tokens_per_s']))


def verify_runtime_policy(policy, deterministic):
    """拒绝把普通模式的吞吐量或 Pilot 当作确定性证据。"""
    if not isinstance(policy, dict) or policy.get('deterministic') is not deterministic:
        raise ValueError('Runtime deterministic policy mismatch.')
    if deterministic and any(policy.get(k) != v for k, v in {
        'warn_only': False, 'cublas': ':4096:8', 'tf32_override': '0',
        'cudnn_benchmark': False, 'matmul_precision': 'highest', 'cudnn_allow_tf32': False,
    }.items()):
        raise ValueError('Incomplete deterministic runtime policy.')


def validate_options(options):
    if type(options.get('deterministic', False)) is not bool:
        raise ValueError('deterministic must be a boolean.')
    ints = ('benchmark_warmup', 'benchmark_steps', 'final_benchmark_warmup', 'final_benchmark_steps', 'pilot_steps', 'pilot_pause_step', 'pilot_eval_batches', 'command_timeout_seconds')
    if any(type(options[k]) is not int or options[k] <= 0 for k in ints):
        raise ValueError('Positive integer validation controls required.')
    if options['pilot_steps'] < 4 or not 0 < options['pilot_pause_step'] < options['pilot_steps'] or not 0 <= options['pilot_warmup'] < options['pilot_steps']:
        raise ValueError('Invalid Pilot pause/warmup.')
    warmup = options['pilot_measurement_warmup']
    if type(warmup) is not int or not 0 <= warmup < min(options['pilot_pause_step'], options['pilot_steps'] - options['pilot_pause_step']):
        raise ValueError('Invalid Pilot measurement warmup.')
    if not 0 < options['max_reserved_fraction'] < 1 or any(not 0 <= options[k] <= .1 for k in ('optimized_loss_rtol','optimized_loss_atol')):
        raise ValueError('Invalid headroom or comparison tolerances.')
    if not options['micro_batch_candidates'] or any(type(m) is not int or m <= 0 for m in options['micro_batch_candidates']):
        raise ValueError('Invalid micro batch candidates.')
    for group in options['optimization_candidates']:
        if not group or len(set(group)) != len(group) or not set(group) <= set(OPTIMIZATIONS):
            raise ValueError('Unknown optimization combination.')


class Readiness:
    def __init__(self, args, options, inventory):
        self.args, self.options, self.inventory = args, options, inventory
        self.root = Path(args.data_root).resolve()
        self.out = Path(args.output_dir).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        self.report = {'status': 'RUNNING', 'formal_training_authorized': False,
                       'inventory_sha256': inventory_digest(inventory), 'world_size': args.world_size,
                       'selected_experiment': args.experiment, 'scope': 'single_experiment',
                       'readiness_config_sha256': sha256(args.config),
                       'commands': [], 'experiments': {}, 'options': options,
                       'backup_receipt': read_json(args.backup_receipt) if args.backup_receipt else None,
                       'backup_verified': False, 'gpu_only': args.gpu_only,
                       'deterministic': options.get('deterministic', False), 'node_hourly_price': args.hourly_price,
                       'currency': args.currency, 'tf32_override': '0', 'python': sys.version,
                       'source_identity': source_identity()}
        self.flush()

    def flush(self):
        write_json(self.out/'readiness_report.json', self.report)

    def run(self, name, module, args, *, distributed=False, optional=False):
        command = [sys.executable, '-m']
        if distributed:
            command += ['torch.distributed.run', '--standalone', f'--nproc-per-node={self.args.world_size}', '-m']
        command += [module, *map(str, args)]
        log = self.out/f'{name}.log'
        record = {'name': name, 'command': command, 'log': str(log), 'status': 'RUNNING'}
        self.report['commands'].append(record)
        self.flush()
        print(f'Running {name}; log: {log}', flush=True)
        try:
            with log.open('w', encoding='utf-8') as f:
                # Linux 独立进程组：失败/超时后清理 torchrun 所有 worker，避免残留占用显存。
                env = {**os.environ, 'PYTHONUTF8': '1', 'OMP_NUM_THREADS': '1',
                       'MKL_NUM_THREADS': '1', 'NVIDIA_TF32_OVERRIDE': '0'}
                if self.options.get('deterministic', False) and distributed and module in {
                    MODULE+'workflow02_benchmark_precision', MODULE+'workflow03_verify_distributed_resume',
                    MODULE+'workflow04_run_experiment',
                }:
                    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
                with subprocess.Popen(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                      env=env, start_new_session=True) as process:
                    try:
                        code = process.wait(timeout=self.options['command_timeout_seconds'])
                    except BaseException:
                        # 先让 torchrun 处理 TERM 并清理 worker；必要时再强制停止。
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                        except ProcessLookupError:
                            process.wait()
                        raise
            record.update(returncode=code, status='PASS' if code == 0 else 'FAIL')
        except subprocess.TimeoutExpired:
            record.update(status='TIMEOUT')
        self.flush()
        if record['status'] == 'TIMEOUT' or (record['status'] != 'PASS' and not optional):
            raise RuntimeError(f'{name} failed: see {log}')
        return record['status'] == 'PASS'

    def benchmark(self, name, config, micro, accumulation, flags, *, profile=False, optional=True, final=False):
        result_path = self.out/f'{name}.json'
        prefix = 'final_' if final else ''
        args = ['--experiment', config, '--precision', 'bf16', '--micro-batch-size', micro,
                '--accumulation-steps', accumulation, '--warmup', self.options[prefix+'benchmark_warmup'],
                '--steps', self.options[prefix+'benchmark_steps'], '--result-json', result_path]
        for flag in flags:
            args += ['--optimize', flag]
        if profile:
            args += ['--profile']
        passed = self.run(name, MODULE+'workflow02_benchmark_precision', args, distributed=True, optional=optional)
        if not passed:
            return dict(status='FAIL', micro_batch_size=micro, accumulation_steps=accumulation, optimize=flags)
        result = read_json(result_path)
        if result['dp'] != self.args.world_size or result['optimize'] != flags or result['micro_batch_size'] != micro or result['accumulation_steps'] != accumulation:
            raise ValueError('Benchmark result does not match requested configuration.')
        verify_runtime_policy(result.get('runtime_policy'), self.options.get('deterministic', False))
        return dict(status='PASS', **result)

    def pilot(self, exp, settings, name, *, resume=False):
        steps = self.options['pilot_steps']
        pause = self.options['pilot_pause_step']
        config = copy.deepcopy(settings)
        config['training'].update(log_interval=1, log_csv=True, eval_interval=steps,
                                  eval_batches=self.options['pilot_eval_batches'], checkpoint_interval=steps,
                                  keep_last_n_checkpoints=2)
        path = self.out/f'{exp}_{name}_pilot.yaml'
        write_yaml(path, config)
        output = self.out/'pilots'
        run_dir = output/config['experiment_name']/name
        cmd = ['--config', path, '--mode', 'pilot', '--run-id', name, '--pilot-steps', steps,
               '--pilot-warmup', self.options['pilot_warmup'], '--device', 'cuda', '--output-root', output]
        if resume:
            self.run(f'{exp}_{name}_pause', MODULE+'workflow04_run_experiment', [*cmd, '--stop-after-step', pause], distributed=True)
            self.run(f'{exp}_{name}_resume', MODULE+'workflow04_run_experiment',
                     [*cmd, '--resume', run_dir/'checkpoints'/f'checkpoint_step_{pause}.pt'], distributed=True)
        else:
            self.run(f'{exp}_{name}', MODULE+'workflow04_run_experiment', cmd, distributed=True)
        result = read_pilot(run_dir, steps, pause if resume else None,
                            measurement_warmup=self.options['pilot_measurement_warmup'])
        for policy in result['runtime_policies']:
            verify_runtime_policy(policy, config['training']['deterministic'])
        return result

    def experiment(self, exp, memory):
        from .workflow07_check_cloud_readiness import check_plan
        settings, accepted, source_config = load_prepared(exp, self.inventory, self.root, self.args.world_size, self.args.formal_output_root)
        settings['training']['deterministic'] = self.options.get('deterministic', False)
        report = self.report['experiments'][exp] = {'source_config': source_config, 'status': 'RUNNING', 'candidates': []}
        path = self.out/f'{exp}_rebound.yaml'
        write_yaml(path, settings)
        plan = check_plan(path, self.args.world_size, output_root=self.args.formal_output_root,
                          source_path_mapper=lambda p: map_source(p, self.inventory, self.root))
        report['plan'] = plan
        if not plan['disk_estimate_ok'] or plan['tokenizer_sha256'] != accepted['stats']['tokenizer_sha256'] or plan['model_parameters'] != accepted['plan']['model_parameters'] or any(plan['budget'][k] != accepted['plan']['budget'][k]
                for k in ('global_batch_size', 'planned_tokens', 'max_steps')):
            raise ValueError(f'{exp}: formal plan differs or disk capacity insufficient.')
        self.flush()
        batch = plan['budget']['global_batch_size']
        candidates = report['candidates']
        fixed = getattr(self.args, 'fixed_micro_batch', None)
        if fixed is not None and (fixed < 1 or batch % (fixed*self.args.world_size)):
            raise ValueError('Fixed micro batch must divide global batch across DP ranks.')
        micros = [fixed] if fixed is not None else candidate_batches(batch, self.args.world_size, self.options['micro_batch_candidates'], settings['training']['micro_batch_size'])
        for micro in micros:
            candidates.append(self.benchmark(f'{exp}_mb{micro}', path, micro, batch//(micro*self.args.world_size), []))
            self.flush()
        try:
            baseline = select_best(candidates, memory, self.options['max_reserved_fraction'])
        except RuntimeError:
            if fixed is not None or any(r['micro_batch_size'] == 1 for r in candidates):
                raise
            candidates.append(self.benchmark(f'{exp}_mb1', path, 1, batch//self.args.world_size, []))
            baseline = select_best(candidates, memory, self.options['max_reserved_fraction'])
        # 每个实验独立搜索，不依赖其它实验的结果。
        groups = self.options['optimization_candidates']
        for i, flags in enumerate(groups):
            if not flags:
                continue
            if 'compile_model' in flags and not self.report['optional_cuda_tests']['compile']:
                continue
            if 'fused_adamw' in flags and not self.report['optional_cuda_tests']['fused']:
                continue
            candidates.append(self.benchmark(f'{exp}_opt{i}', path, baseline['micro_batch_size'], baseline['accumulation_steps'], flags))
            self.flush()
        # 最多两个最快候选；确定性模式额外保留基线，不做全排列。
        fraction = self.options['max_reserved_fraction']
        finalists = top_candidates(candidates, memory, fraction)
        if settings['training']['deterministic'] and baseline not in finalists:
            finalists.append(baseline)  # 确定性模式保留无显式优化的回退候选
        retests = report['final_retests'] = []
        for i, row in enumerate(finalists):
            retests.append(self.benchmark(f'{exp}_final{i}', path, row['micro_batch_size'],
                                          row['accumulation_steps'], row['optimize'], final=True))
            self.flush()
        # 选择最快且严格续训、独立重复训练及显存检查均通过的候选。
        # 仅数值/显存比较失败时尝试其他候选；子进程错误、数据错误不掩盖。
        remaining = list(retests)
        attempts = report['pilot_attempts'] = []
        remaining = [row for row in remaining if row.get('status') == 'PASS' and
                     0 < row['peak_reserved_bytes'] <= memory*fraction and
                     math.isfinite(row['tokens_per_s']) and row['tokens_per_s'] > 0]
        while remaining:
            best = select_final(remaining, memory, fraction)
            remaining.remove(best)
            label = f"candidate{len(attempts)}"
            settings['training'].update(micro_batch_size=best['micro_batch_size'],
                                        gradient_accumulation_steps=best['accumulation_steps'],
                                        **{k: k in best['optimize'] for k in OPTIMIZATIONS})
            attempt = dict(candidate=best, status='RUNNING')
            attempts.append(attempt)
            self.flush()
            continuous = self.pilot(exp, settings, label+'_continuous')
            resumed = self.pilot(exp, settings, label+'_resumed', resume=True)
            repeated = self.pilot(exp, settings, label+'_repeat') if settings['training']['deterministic'] else None
            attempt.update(continuous=continuous, resumed=resumed, repeated=repeated)
            self.flush()
            try:
                compare_pilots(continuous, resumed, strict=True)
                if repeated is not None:
                    compare_pilots(continuous, repeated, strict=True)
                if max(x['peak_reserved_bytes'] for x in (continuous, resumed, repeated) if x is not None) > memory*fraction:
                    raise ValueError('Actual Pilot exceeds configured memory headroom.')
            except (ValueError, AssertionError) as exc:
                # 身份不匹配不是可接受的性能回退理由。
                if 'identity mismatch' in str(exc).lower() or 'runtime policy' in str(exc).lower():
                    raise
                attempt.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
                self.flush()
                continue
            if best['optimize']:
                ref = copy.deepcopy(settings)
                ref['training'].update(dict.fromkeys(OPTIMIZATIONS, False))
                baseline_pilot = self.pilot(exp, ref, label+'_bf16_reference')
                attempt['bf16_reference'] = baseline_pilot
                try:
                    compare_pilots(baseline_pilot, continuous, strict=False, rtol=self.options['optimized_loss_rtol'], atol=self.options['optimized_loss_atol'])
                except ValueError as exc:
                    if 'identity mismatch' in str(exc).lower() or 'runtime policy' in str(exc).lower():
                        raise
                    attempt.update(status='FAIL', error=str(exc))
                    self.flush()
                    continue
                report['bf16_reference'] = baseline_pilot
            attempt['status'] = 'PASS'
            report.update(selected=best, continuous=continuous, resumed=resumed,
                          repeated=repeated, strict_resume='PASS',
                          strict_repeat='PASS' if repeated is not None else 'NOT_RUN')
            self.flush()
            break
        else:
            raise RuntimeError('No candidate passed unchanged Pilot readiness criteria.')
        report['backend_profile'] = self.benchmark(f'{exp}_selected_profile', path, best['micro_batch_size'], best['accumulation_steps'], best['optimize'], profile=True, optional=False)
        self.flush()
        from Step05_inference_pipeline.inference00_config import InferenceConfig
        from Step05_inference_pipeline.inference04_engine import InferenceEngine
        engine = InferenceEngine(InferenceConfig(checkpoint_path=resumed['checkpoint'], tokenizer_path=resumed['tokenizer'],
                                                 device='cuda', max_new_tokens=8, greedy=True))
        if engine.checkpoint_step != self.options['pilot_steps']:
            raise ValueError('Unexpected inference checkpoint step.')
        report['generation'] = engine.generate('Hello', include_prompt=False)
        if not isinstance(report['generation'], str):
            raise ValueError('Inference did not return text.')
        del engine
        import torch
        torch.cuda.empty_cache()
        rate = continuous['steady_tokens_per_s']
        hours = plan['budget']['planned_tokens']/rate/3600
        report.update(estimated_training_hours=hours, estimated_training_cost=hours*self.args.hourly_price,
                      cost_currency=self.args.currency, estimate_scope='steady real train steps only; excludes I/O, compile, evaluation, checkpoint and restart overhead')
        final = self.out/f'{exp}_formal_candidate.yaml'
        write_yaml(final, settings)
        report.update(status='PASS', candidate_config=str(final), candidate_config_sha256=sha256(final))
        self.flush()

    def execute(self):
        from .workflow07_check_cloud_readiness import check_devices
        self.report['target_data'] = verify_inventory(self.inventory, self.root)
        if not getattr(self.args, 'gpu_only', False):
            check_backup_receipt(self.report['backup_receipt'], self.inventory, self.root)
            self.report['backup_verified'] = True
        devices = check_devices(self.args.world_size)
        self.report['devices'] = devices
        self.flush()
        if not devices['ok']:
            raise RuntimeError('Target CUDA/NCCL/native BF16 unavailable.')
        self.report['runtime_identity'] = runtime_identity(self.args.world_size)
        # 预留连续、暂停、恢复及可选参考组 checkpoint 的磁盘空间；保守估计。
        exp = self.args.experiment
        params = read_json(accepted_marker(self.root, self.inventory, exp))['plan']['model_parameters']
        # 最多 3 个候选；保留连续、重复、暂停、恢复、参考 checkpoint 证据。
        pilot_disk_estimate = params * 12 * (15 if self.report.get('deterministic', False) else 5)
        if shutil.disk_usage(self.out).free < pilot_disk_estimate:
            raise RuntimeError(f'Insufficient Pilot disk space: conservative estimate {pilot_disk_estimate} bytes.')
        self.report['pilot_disk_estimate_bytes'] = pilot_disk_estimate
        self.run('environment', 'Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment', ['--step', 5])
        self.run('regression', 'pytest', ['Test', '-q', '-k', 'not test_cuda_fused_adamw and not test_cuda_compile_preserves_parameter_identity', f'--junitxml={self.out}/regression.xml'])
        self.run('ddp_fp32', MODULE+'workflow01_verify_ddp', ['--device', 'cuda', '--precision', 'fp32'], distributed=True)
        self.run('ddp_bf16', MODULE+'workflow01_verify_ddp', ['--device', 'cuda', '--precision', 'bf16'], distributed=True)
        resume_args = ['--device', 'cuda', '--precision', 'bf16', '--checkpoint', self.out/'tiny_resume.pt']
        if self.report.get('deterministic', False):
            resume_args += ['--deterministic']
        self.run('resume_bf16', MODULE+'workflow03_verify_distributed_resume', resume_args, distributed=True)
        # GPU 专项测试：必须实际通过而不是 pytest skip；未通过的可选优化不参与筛选。
        test = 'Test/test_phase_B/test_phaseb04_mixed_precision.py'
        self.report['optional_cuda_tests'] = {}
        for name, case in [('fused','test_cuda_fused_adamw'), ('compile','test_cuda_compile_preserves_parameter_identity')]:
            xml = self.out/f'cuda_{name}.xml'
            ok = self.run(f'cuda_{name}', 'pytest', [f'{test}::{case}', '-q', f'--junitxml={xml}'], optional=True)
            if ok:
                import xml.etree.ElementTree as ET
                cases = ET.parse(xml).findall('.//testcase')
                ok = len(cases) == 1 and not any(cases[0].find(tag) is not None for tag in ('skipped', 'failure', 'error'))
            self.report['optional_cuda_tests'][name] = ok
        self.flush()
        memory = min(d['memory_bytes'] for d in devices['devices'])
        self.experiment(exp, memory)
        if set(self.report['experiments']) != {exp} or self.report['experiments'][exp].get('status') != 'PASS':
            raise RuntimeError(f'{exp}: selected experiment did not pass.')
        self.report['estimate_scope'] = 'selected experiment only'
        self.report['estimated_total_training_hours'] = sum(r['estimated_training_hours'] for r in self.report['experiments'].values())
        self.report['estimated_total_training_cost'] = sum(r['estimated_training_cost'] for r in self.report['experiments'].values())
        self.report['status'] = ('GPU_PASS_BACKUP_REQUIRED' if getattr(self.args, 'gpu_only', False)
                                 else 'PASS_PENDING_MANUAL_FREEZE')
        self.flush()


def read_pilot(run, steps, pause=None, *, measurement_warmup=1):
    manifest = read_json(run/'experiment_manifest.json')
    sessions = manifest['sessions']
    expected = ['completed'] if pause is None else ['paused', 'completed']
    if manifest['status'] != 'completed' or [s['status'] for s in sessions] != expected or [s['start_step'] for s in sessions] != ([0] if pause is None else [0,pause]):
        raise ValueError('Pilot manifest/session sequence mismatch.')
    with (run/'checkpoints/training_metrics.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    train = [r for r in rows if r['event'] == 'train']
    evaluation = [r for r in rows if r['event'] == 'eval' and int(r['step']) == steps]
    if [int(r['step']) for r in train] != list(range(1, steps+1)) or len(evaluation) != 1:
        raise ValueError('Pilot metrics incomplete.')
    keys = ('train_loss','grad_norm','adamw_lr','muon_lr')
    metrics = [{k: float(r[k]) for k in keys} for r in train]
    val = {k: float(evaluation[0][k]) for k in ('val_loss','perplexity')}
    if not all(math.isfinite(v) for m in [*metrics,val] for v in m.values()):
        raise ValueError('Pilot nonfinite loss/metrics.')
    if type(measurement_warmup) is not int or measurement_warmup < 0:
        raise ValueError('Invalid Pilot measurement warmup.')
    steady = [float(r['tokens_per_s']) for r in train
              if int(r['step']) > measurement_warmup and
              not (pause is not None and pause < int(r['step']) <= pause + measurement_warmup)]
    if not steady or any(not math.isfinite(float(r['tokens_per_s'])) or float(r['tokens_per_s']) <= 0 for r in train):
        raise ValueError('Invalid Pilot throughput.')
    return dict(checkpoint=str(run/'checkpoints'/f'checkpoint_step_{steps}.pt'), tokenizer=str(run/'tokenizer.json'),
                metrics=metrics, validation=val, peak_reserved_bytes=max(int(r['peak_reserved_bytes']) for r in rows if r['peak_reserved_bytes']),
                steady_tokens_per_s=len(steady)/sum(1/v for v in steady),
                dataset_sha256=sessions[0]['dataset_sha256'], tokenizer_sha256=sessions[0]['tokenizer_sha256'], steps=steps,
                runtime_policies=[s.get('runtime_policy') for s in sessions])


def compare_pilots(reference, actual, *, strict, rtol=1e-4, atol=1e-5):
    import torch
    from .workflow03_verify_distributed_resume import assert_state_close
    for key in ('dataset_sha256', 'tokenizer_sha256', 'steps'):
        if reference[key] != actual[key]:
            raise ValueError(f'Pilot identity mismatch: {key}')
    if 'runtime_policies' in reference and 'runtime_policies' in actual:
        policies = [*reference['runtime_policies'], *actual['runtime_policies']]
        if any(p != policies[0] for p in policies):
            raise ValueError('Pilot runtime policy mismatch.')
    if len(reference['metrics']) != len(actual['metrics']):
        raise ValueError('Pilot length mismatch.')
    for a, b in zip(reference['metrics'], actual['metrics']):
        for key in a if strict else ('train_loss',):
            if not math.isclose(a[key], b[key], rel_tol=rtol, abs_tol=atol):
                raise ValueError(f'Pilot metric mismatch: {key}')
    if not math.isclose(reference['validation']['val_loss'], actual['validation']['val_loss'], rel_tol=rtol, abs_tol=atol):
        raise ValueError('Pilot validation loss mismatch.')
    if not strict:
        return  # 优化对照只声明短程 loss 稳定，不声称逐参数等价。
    a = torch.load(reference['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    b = torch.load(actual['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
    for key in ('global_step','dataset_sha256','tokenizer_sha256','format','model_config',
                'world_size','rank_rng_states','task_identity'):
        if key in a or key in b:
            try:
                assert_state_close(a[key], b[key])
            except (AssertionError, KeyError) as exc:
                raise ValueError(f'Pilot checkpoint identity mismatch: {key}') from exc
    a_det = (a.get('training_config') or {}).get('deterministic', False)
    b_det = (b.get('training_config') or {}).get('deterministic', False)
    if a_det != b_det or ('runtime_policies' in reference and reference['runtime_policies'][0] is not None
                          and a_det is not reference['runtime_policies'][0]['deterministic']):
        raise ValueError('Pilot checkpoint runtime policy mismatch.')
    for key in ('model','optimizers'):
        assert_state_close(a[key], b[key])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    freeze = sub.add_parser('freeze-data', help='Freeze a verified preparation run for backup and GPU readiness')
    freeze.add_argument('--data-root', required=True, type=Path)
    freeze.add_argument('--prepared-run', required=True, type=Path)
    freeze.add_argument('--output', required=True, type=Path)
    files = sub.add_parser('list-files', help='Generate rsync --files-from list from the new inventory')
    files.add_argument('--output', required=True, type=Path)
    verify = sub.add_parser('verify-data', help='Full SHA256 verify on backup or target host')
    verify.add_argument('--data-root', required=True, type=Path)
    verify.add_argument('--receipt', required=True, type=Path)
    run = sub.add_parser('run', help='Run target GPU readiness for one experiment, never formal training')
    run.add_argument('--experiment', required=True, choices=EXPERIMENTS)
    run.add_argument('--data-root', required=True, type=Path)
    run.add_argument('--backup-receipt', type=Path)
    run.add_argument('--confirm-independent-backup', action='store_true')
    run.add_argument('--gpu-only', action='store_true', help='GPU evidence only; backup and B08 authorization remain pending')
    run.add_argument('--fixed-micro-batch', type=int, help='Optional measured micro batch to avoid repeating the full search')
    run.add_argument('--world-size', required=True, type=int)
    run.add_argument('--output-dir', required=True, type=Path)
    run.add_argument('--formal-output-root', required=True, type=Path)
    run.add_argument('--hourly-price', required=True, type=float, help='Total node price/hour, not per GPU')
    run.add_argument('--currency', required=True)
    run.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    for action in (files, verify, run):
        action.add_argument('--inventory', required=True, type=Path)
    args = parser.parse_args(argv)
    if args.action == 'freeze-data':
        inventory = freeze_inventory(args.data_root, args.prepared_run)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(inventory, stream, indent=2, ensure_ascii=False)
        print(f"Frozen {inventory['file_count']} files: {args.output}")
        return 0
    inventory = load_inventory(args.inventory)
    if args.action == 'list-files':
        with args.output.open('x', encoding='utf-8') as f:
            f.write(''.join(item['path']+'\n' for item in inventory['files']))
        return 0
    if args.action == 'verify-data':
        if args.receipt.exists():
            raise FileExistsError('Use a new receipt path; do not overwrite prior evidence.')
        receipt = verify_inventory(inventory, args.data_root)
        write_json(args.receipt, receipt)
        print(json.dumps(receipt, indent=2))
        return 0
    if args.gpu_only:
        if args.backup_receipt or args.confirm_independent_backup:
            parser.error('--gpu-only cannot be combined with backup arguments.')
    elif not args.backup_receipt or not args.confirm_independent_backup:
        parser.error('Use an independent backup receipt and confirmation, or explicitly --gpu-only.')
    if args.fixed_micro_batch is not None and args.fixed_micro_batch < 1:
        parser.error('--fixed-micro-batch must be positive.')
    if sys.platform != 'linux':
        parser.error('Target GPU readiness runner requires Linux; list-files and verify-data are cross-platform.')
    if args.world_size < 1 or not math.isfinite(args.hourly_price) or args.hourly_price < 0:
        parser.error('Positive world-size and finite nonnegative node hourly price required.')
    if any(k in os.environ for k in ('RANK','LOCAL_RANK','WORLD_SIZE')):
        parser.error('Run Workflow11 once with python, not torchrun.')
    args.formal_output_root = args.formal_output_root.resolve()
    options = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    validate_options(options)
    readiness = Readiness(args, options, inventory)
    try:
        readiness.execute()
    except BaseException as exc:
        readiness.report.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        readiness.flush()
        raise
    print(f'Readiness complete; manual freeze still required: {readiness.out}/readiness_report.json')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
