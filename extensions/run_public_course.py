"""Train the public phone models, select by validation loss and evaluate unseen subjects."""
import argparse
import json
import os
import random
import runpy
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from prepare_public_data import UNRELEASED_TRAIN_SESSION


def best_checkpoint(run):
    # Both trainers write numbered checkpoints only when validation improves.
    candidates = [(int(p.stem.split('_')[-1]), p) for p in (run / 'checkpoints').glob('checkpoint_*.pt')
                  if p.stem.split('_')[-1].isdigit()]
    if not candidates:
        raise RuntimeError(f'No validation-selected checkpoint in {run}')
    return max(candidates)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/public/sequences'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pilot', action='store_true', help='one recording per split, small LSTM and one epoch per stage')
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    data = args.data
    split = {}
    for label in ('train', 'val', 'test_unseen'):
        source = Path(f'lists/list_{label}.txt')
        names = source.read_text().split()
        if label == 'train':
            names = [n for n in names if n != UNRELEASED_TRAIN_SESSION]
        if args.pilot:
            names = [next(n for n in names if (data / n / 'data.hdf5').exists())]
        missing = [n for n in names if not (data / n / 'info.json').exists()]
        if missing:
            raise ValueError(f'{label}: missing {missing}')
        split[label] = root / f'{label}.txt'
        split[label].write_text('\n'.join(names) + '\n')
    subjects = lambda label: {n.split('_')[0] for n in split[label].read_text().split()}
    if subjects('test_unseen') & (subjects('train') | subjects('val')):
        raise ValueError('Unseen test subjects overlap with model development')
    config = json.loads(Path('config/heading_public_course.json').read_text())
    width = 32 if args.pilot else 200
    config.update(layer_size=width, data_dir=str(data), train_list=str(split['train']),
                  val_list=str(split['val']), epochs=1 if args.pilot else 53,
                  batch_size=2 if args.pilot else 2, step_size=2000 if args.pilot else 1000)
    config_file = root / 'heading.json'
    config_file.write_text(json.dumps(config, indent=2) + '\n')
    env = dict(os.environ, PYTHONUNBUFFERED='1', MPLBACKEND='Agg')
    commands = []
    def run(script, *arguments):
        cmd = [str(x) for x in (script, *arguments)]
        commands.append(cmd)
        (root / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
        print('Running', script, flush=True)
        with (root / 'run.log').open('a') as log:
            subprocess.run([sys.executable, __file__, '--stage', *cmd], check=True, env=env,
                           stdout=log, stderr=subprocess.STDOUT)
    res, course, drift = [root / s for s in ('resnet', 'course', 'drift')]
    run('source/ronin_resnet.py', '--dataset', 'public_gyro_yaw', '--root_dir', data,
        '--train_list', split['train'], '--val_list', split['val'], '--out_dir', res,
        '--num_workers', 0, '--epochs', 1 if args.pilot else 9, '--step_size', 400 if args.pilot else 100,
        '--batch_size', 8 if args.pilot else 16)
    run('source/ronin_body_heading.py', '--config', config_file, '--out_dir', course, 'train')
    run('source/ronin_heading_drift.py', '--dataset', 'public_course', '--data_dir', data, '--init',
        best_checkpoint(course), '--out_dir', drift, '--train_list', split['train'], '--val_list', split['val'],
        '--layer_size', width, '--num_workers', 0, '--batch_size', 1, '--epochs', 1 if args.pilot else 5)
    test = split['test_unseen']
    velocity = root / 'velocity_predictions'
    run('extensions/export_ronin_velocity_heading.py', '--public_course', '--model_path', best_checkpoint(res),
        '--test_list', test, '--out_dir', velocity, '--data_dir', data, '--align', 'center', '--batch_size', 32, '--save_velocity')
    for model in (course, drift):
        run('source/ronin_body_heading.py', '--config', config_file, '--cpu', '--out_dir', model / 'predictions',
            'test', '--model_path', best_checkpoint(model), '--test_list', test, '--fast_test')
    ensemble = root / 'ensemble'
    run('extensions/ensemble_heading.py', ensemble, drift / 'predictions', velocity)
    run('extensions/evaluate_public_course.py', '--data', data, '--split', test, '--velocity', velocity,
        '--course', course / 'predictions', '--drift', drift / 'predictions',
        '--ensemble', ensemble, '--output', root / 'metrics.json')


if __name__ == '__main__':
    if sys.argv[1:2] == ['--stage']:
        random.seed(2026)
        np.random.seed(2026)
        torch.manual_seed(2026)
        torch.set_num_threads(int(os.environ.get('RONIN_THREADS', '4')))
        sys.argv = sys.argv[2:]
        sys.path.insert(0, str(Path(sys.argv[0]).resolve().parent))
        runpy.run_path(sys.argv[0], run_name='__main__')
    else:
        main()
