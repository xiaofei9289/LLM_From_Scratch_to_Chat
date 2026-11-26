"""单设备端到端 Pilot：独立进程训练、暂停、严格续训、加载模型推理。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from Experiment_Settings.config_loader.config_loader import load_experiment
from Experiment_Settings.experiment_runner import _name
from .workflow05_prepare_experiment_data import prepare_experiment_data


def local_pilot(config_path, prepared_dir, *, run_id, steps, pause_step, device='cpu', prompt='Hello', output_root=None):
    if int(os.environ.get('WORLD_SIZE','1')) != 1 or not 0 < pause_step < steps:
        raise ValueError('Local Pilot requires one process and 0 < pause_step < steps.')
    run_id = _name(run_id)
    config = prepare_experiment_data(config_path, prepared_dir)
    settings = load_experiment(config)
    root = Path(output_root or settings.get('output', {}).get('root_dir','outputs/experiments')).resolve()
    run = root / _name(settings['experiment_name']) / run_id
    command = [sys.executable, '-m', 'Workflows.Phase_B_Base_Model_Scaling.workflow04_run_experiment',
               '--config', str(config), '--mode', 'pilot', '--run-id', run_id, '--pilot-steps', str(steps),
               '--device', device, '--output-root', str(root)]
    subprocess.run([*command, '--stop-after-step', str(pause_step)], check=True)
    paused = run/'checkpoints'/f'checkpoint_step_{pause_step}.pt'
    subprocess.run([*command, '--resume', str(paused)], check=True)
    from Step05_inference_pipeline.inference00_config import InferenceConfig
    from Step05_inference_pipeline.inference04_engine import InferenceEngine
    engine = InferenceEngine(InferenceConfig(checkpoint_path=str(run/'checkpoints'/f'checkpoint_step_{steps}.pt'),
                                             tokenizer_path=str(run/'tokenizer.json'), device=device,
                                             max_new_tokens=8, greedy=True))
    manifest = json.loads((run/'experiment_manifest.json').read_text(encoding='utf-8'))
    if engine.checkpoint_step != steps or manifest['status'] != 'completed' or [s['status'] for s in manifest['sessions']] != ['paused','completed']:
        raise RuntimeError('Pilot did not finish the planned pause/resume sequence.')
    result = dict(checkpoint_step=engine.checkpoint_step, prompt=prompt,
                  generation=engine.generate(prompt), sessions=[s['status'] for s in manifest['sessions']])
    (run/'local_pilot_result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--steps', type=int, default=4)
    parser.add_argument('--pause-step', type=int, default=2)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--prompt', default='Hello')
    parser.add_argument('--output-root')
    args = vars(parser.parse_args(argv))
    config = args.pop('config')
    prepared = args.pop('prepared_dir')
    local_pilot(config, prepared, **args)


if __name__ == '__main__':
    main()
