#!/usr/bin/env bash
# Run from the project root. No dependency installation or source changes.
set -u
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
cd /workspace/LLM_From_Scratch_to_Chat || exit 1
if ! command -v uv >/dev/null || [[ ! -x .venv/bin/python ]]; then
    echo '[FAIL] uv or project .venv/bin/python not found; existing environment required.'
    exit 1
fi
uv run --no-sync python - "$@" <<'PY'
import importlib
import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

results = []
full = '--full' in sys.argv[1:]
py = sys.executable

def report(name, status, detail=''):
    results.append((name, status, str(detail)))
    print(f'[{status}] {name}: {detail}', flush=True)
    return status == 'PASS'

def run(name, args, seconds=120, env=None):
    print(f'\n--- {name} ---', flush=True)
    try:
        rc = subprocess.run(['timeout', '-k', '10s', f'{seconds}s', *args], env=env).returncode
        return report(name, 'PASS' if rc == 0 else 'FAIL', f'exit={rc}' + (' (timeout)' if rc in (124, 137) else ''))
    except OSError as exc:
        return report(name, 'FAIL', exc)

print('=== Cloud environment verification ===', flush=True)
print('Project:', Path.cwd(), '\nPython:', py, flush=True)
report('Python 3.12+', 'PASS' if sys.version_info >= (3, 12) else 'FAIL', sys.version.split()[0])
run('uv version', ['uv', '--version'])
run('NVIDIA driver / GPU inventory', ['nvidia-smi'])
run('Lockfile consistency', ['uv', 'lock', '--check'])
run('Installed dependency compatibility', ['uv', 'pip', 'check', '--python', py])
for path in (Path.cwd(), Path('/root/rivermind-data')):
    if path.exists():
        print(f'[INFO] Disk {path}: {shutil.disk_usage(path).free / 2**30:.2f} GiB free', flush=True)

try:
    config = tomllib.loads(Path('pyproject.toml').read_text(encoding='utf-8'))
    def declared(items, package):
        return any(isinstance(x, str) and re.match(r'^\s*'+re.escape(package)+r'(?=$|[\s<>=!~;\[])', x, re.I) for x in items)
    for package, items, location in (
        ('pytest', config.get('dependency-groups', {}).get('dev', []), 'dependency-groups.dev'),
        ('huggingface-hub', config.get('project', {}).get('optional-dependencies', {}).get('hf', []), 'project.optional-dependencies.hf'),
    ):
        report(f'{package} declared', 'PASS' if declared(items, package) else 'FAIL', location)
except Exception as exc:
    report('pyproject.toml inspection', 'FAIL', exc)

installed = {}
for package, module in [('torch','torch'), ('numpy','numpy'), ('pyarrow','pyarrow.parquet'), ('pyyaml','yaml'), ('regex','regex'), ('requests','requests'), ('tiktoken','tiktoken'), ('pytest','pytest'), ('huggingface-hub','huggingface_hub')]:
    try:
        installed[package] = importlib.import_module(module)
        version = md.version(package)
        expected = {'pytest':'9.2.0', 'huggingface-hub':'1.16.1'}.get(package)
        report(f'{package} import/version', 'PASS' if expected is None or version == expected else 'FAIL', version + (f' (expected {expected})' if expected else ''))
    except Exception as exc:
        installed.pop(package, None)
        report(f'{package} import/version', 'FAIL', f'{type(exc).__name__}: {exc}')

torch = installed.get('torch')
gpu_ok = False
gloo = nccl = False
if torch is not None:
    try:
        import torch.distributed as dist
        print(f'[INFO] torch={torch.__version__}, runtime CUDA={torch.version.cuda}, arch={torch.cuda.get_arch_list()}', flush=True)
        gloo, nccl = dist.is_gloo_available(), dist.is_nccl_available()
        report('Gloo compiled backend', 'PASS' if gloo else 'FAIL')
        report('NCCL compiled backend', 'PASS' if nccl else 'FAIL')
        count = torch.cuda.device_count()
        gpu_ok = report('CUDA / 2 visible GPUs', 'PASS' if torch.cuda.is_available() and count == 2 else 'FAIL', f'count={count}')
        for i in range(count):
            try:
                with torch.cuda.device(i):
                    p = torch.cuda.get_device_properties(i)
                    print(f'[INFO] GPU {i}: {p.name}, SM {p.major}.{p.minor}, {p.total_memory/2**30:.2f} GiB', flush=True)
                    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
                    report(f'GPU {i} native BF16', 'PASS' if bf16 else 'SKIP', 'supported' if bf16 else 'not supported; FP32 validation only')
                    x = torch.randn(1024, 1024, device=f'cuda:{i}', requires_grad=True)
                    loss = (x @ x.T).square().mean()
                    loss.backward()
                    torch.cuda.synchronize(i)
                    if not (torch.isfinite(loss).item() and torch.isfinite(x.grad).all().item()):
                        raise RuntimeError('non-finite loss or gradients')
                    report(f'GPU {i} FP32 forward/backward', 'PASS', f'loss={loss.item():.4f}')
                    del x, loss
            except Exception as exc:
                gpu_ok = False
                report(f'GPU {i} FP32 forward/backward', 'FAIL', exc)
    except Exception as exc:
        gpu_ok = False
        report('CUDA/backend inspection', 'FAIL', exc)
else:
    report('CUDA/backend inspection', 'SKIP', 'torch import failed')

run('Project Step00-05 environment/import workflow', [py,'-m','Workflows.Phase_A_Base_Pipeline.environment_validation.workflow01_check_environment','--step','5'])
base = 'Workflows.Phase_B_Base_Model_Scaling.'
launcher = [py,'-m','torch.distributed.run','--standalone','--nproc-per-node=2','-m']
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','TORCHELASTIC_USE_AGENT_STORE'):
    env.pop(key, None)
# Do not inherit the Windows workaround for Linux launcher validation.
env.pop('USE_LIBUV', None)
mesh_ok = {}
for device, ready in [('cpu', gloo), ('cuda', gpu_ok and nccl)]:
    name = f'{device.upper()} actual communication / DeviceMesh'
    if ready:
        mesh_ok[device] = run(name, launcher+[base+'workflow00_verify_parallel_mesh','--device',device], env=env)
    else:
        mesh_ok[device] = report(name, 'SKIP', 'backend or GPU prerequisite failed')

if full:
    if 'pytest' in installed:
        run('Local Pilot tests', [py,'-m','pytest','Test/test_phase_B/test_phaseb09_local_pilot.py','-q','-rs','-p','no:cacheprovider'], 600)
        run('Full pytest regression (GPU visible)', [py,'-m','pytest','Test','-q','-rs','-p','no:cacheprovider'], 900)
    else:
        report('Pytest regression', 'SKIP', 'pytest not installed')
    if mesh_ok.get('cuda'):
        run('Two-GPU FP32 DDP', launcher+[base+'workflow01_verify_ddp','--device','cuda','--precision','fp32'], 300, env)
        run('Two-GPU FP32 DDP bucket view', launcher+[base+'workflow01_verify_ddp','--device','cuda','--precision','fp32','--bucket-view'], 300, env)
        import tempfile
        with tempfile.TemporaryDirectory(prefix='llm_resume_') as tmp:
            run('Two-GPU distributed resume', launcher+[base+'workflow03_verify_distributed_resume','--device','cuda','--precision','fp32','--checkpoint',str(Path(tmp)/'resume.pt')], 300, env)
    else:
        report('GPU DDP / resume', 'SKIP', 'CUDA mesh prerequisite failed')
else:
    report('Full regression / DDP training / resume', 'SKIP', 'run with --full after environment passes')

print('\n========== FINAL SUMMARY ==========', flush=True)
for name, status, detail in results:
    print(f'[{status}] {name}' + (f': {detail}' if detail else ''))
print('TOTAL:', ' | '.join(f'{s}={sum(r[1]==s for r in results)}' for s in ('PASS','FAIL','SKIP')))
failed = any(r[1]=='FAIL' for r in results)
print('RESULT:', 'NOT READY - review FAIL entries' if failed else 'CHECKS PASSED - review SKIP entries')
sys.exit(1 if failed else 0)
PY
