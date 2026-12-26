"""Compare frozen course checkpoints exclusively on the published validation split."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np

from evaluate import score

RUN = Path('runs/public_full').resolve()
REVIEW = RUN / 'review'
OUT = RUN.parent / 'public_validation'
DATA = RUN.parents[1] / 'data/public/sequences'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register():
    split = RUN / 'val.txt'
    names = split.read_text().split()
    if len(set(names)) != 16 or set(names) & set((RUN / 'test_unseen.txt').read_text().split()):
        raise ValueError('Validation split is invalid')
    weights = [RUN / f'{stage}/checkpoints/checkpoint_{index}.pt'
               for stage, index in [('resnet', 8), ('course', 3), ('course', 7)]]
    plan = {'split_sha256': digest(split), 'recordings': names,
            'checkpoints': {str(p): digest(p) for p in weights},
            'plateau': {'minimum_comparable_checkpoints': 3, 'course_deg': 0.5,
                        'drift_deg': 0.5, 'trajectory_rmse_m': 0.25}}
    path = REVIEW / 'validation-protocol.json'
    if not path.exists():
        path.write_text(json.dumps(plan, indent=2) + '\n')
    return json.loads(path.read_text())


def main():
    start = time.monotonic()
    plan = register()
    if digest(RUN / 'val.txt') != plan['split_sha256']:
        raise ValueError('Validation split changed')
    if any(digest(Path(p)) != sha for p, sha in plan['checkpoints'].items()):
        raise ValueError('Pinned checkpoint changed')
    OUT.mkdir(exist_ok=False)
    checkpoints = {3, 7}
    for path in (RUN / 'course/checkpoints').glob('checkpoint_*.pt'):
        tag = path.stem.rsplit('_', 1)[-1]
        if tag.isdecimal():
            checkpoints.add(int(tag))
    # Keep the frozen comparison and coalesce later saved improvements.
    selected = sorted({3, 7, max(checkpoints)})
    plan['dispatch_course_checkpoints'] = {
        str(index): digest(RUN / f'course/checkpoints/checkpoint_{index}.pt') for index in selected}
    (OUT / 'protocol.json').write_text(json.dumps(plan, indent=2))

    split = OUT / 'val.txt'
    split.write_bytes((RUN / 'val.txt').read_bytes())
    workspace = REVIEW / 'resume-probe'
    commands = []
    env = dict(os.environ, RONIN_THREADS=os.environ.get('RONIN_VALIDATION_THREADS', '2'), OMP_NUM_THREADS=os.environ.get('RONIN_VALIDATION_THREADS', '2'), MPLBACKEND='Agg', PYTHONUNBUFFERED='1')

    def run(script, *args):
        command = [sys.executable, 'extensions/run_public_course.py', '--stage', script, *map(str, args)]
        commands.append(command)
        (OUT / 'commands.json').write_text(json.dumps(commands, indent=2))
        with (OUT / 'run.log').open('a') as log:
            subprocess.run(command, cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    velocity = OUT / 'velocity'
    run('extensions/export_ronin_velocity_heading.py', '--public_course', '--model_path',
        RUN / 'resnet/checkpoints/checkpoint_8.pt', '--data_dir', DATA, '--test_list', split,
        '--out_dir', velocity, '--align', 'center', '--batch_size', 32, '--save_velocity')
    variants = {'resnet_direction': velocity}
    config = json.loads((RUN / 'heading.json').read_text())
    config['data_dir'] = str(DATA)
    config_path = OUT / 'heading.json'
    config_path.write_text(json.dumps(config))
    for index in selected:
        course = OUT / f'course_{index}'
        ensemble = OUT / f'course_ensemble_{index}'
        run('source/ronin_body_heading.py', '--config', config_path, '--cpu', '--out_dir', course,
            'test', '--model_path', RUN / f'course/checkpoints/checkpoint_{index}.pt',
            '--test_list', split, '--fast_test')
        run('extensions/ensemble_heading.py', ensemble, course, velocity)
        variants[course.name] = course
        variants[ensemble.name] = ensemble
    sessions = {}
    for name in plan['recordings']:
        folder = DATA / name
        frame = json.loads((folder / 'info.json').read_text()).get('start_frame', 0)
        with h5py.File(folder / 'data.hdf5') as f:
            ts, xy = f['synced/time'][frame:], f['pose/tango_pos'][frame:, :2]
        v = np.load(velocity / f'{name}_vel.npy')
        headings = {key: np.load(path / f'{name}_lstm_heading.npy')[:, :2] for key, path in variants.items()}
        end = ((len(ts) - 1) // 200) * 200
        shared = np.logical_and.reduce([
            np.linalg.norm(h[:end].reshape(-1, 200, 2).mean(axis=1), axis=1) > 1e-9 for h in headings.values()
        ])
        sessions[name] = {key: score(ts, xy, v, h, shared) for key, h in headings.items()}
    keys = ('moving_course_deg', 'drift120_deg', 'trajectory_rmse_m')
    def aggregate(get_values):
        values = {name: v for name, v in get_values.items() if v is not None}
        return {'mean': float(np.mean(list(values.values()))) if values else None,
                'eligible_recordings': len(values), 'per_recording': values}
    summary = {variant: {key: aggregate({name: row[variant][key] for name, row in sessions.items()})
                         for key in keys} for variant in variants}
    paired = {}
    for left, right in [('course_7', 'course_3'), ('course_ensemble_7', 'course_ensemble_3'),
                        ('course_ensemble_3', 'resnet_direction'), ('course_ensemble_7', 'resnet_direction')]:
        paired[f'{left}_minus_{right}'] = {
            key: aggregate({name: row[left][key]-row[right][key] for name, row in sessions.items()
                            if row[left][key] is not None and row[right][key] is not None}) for key in keys}
    if selected[-1] > 7:
        latest = selected[-1]
        for kind in ('course', 'course_ensemble'):
            left, right = f'{kind}_{latest}', f'{kind}_7'
            paired[f'{left}_minus_{right}'] = {
                key: aggregate({name: row[left][key]-row[right][key] for name, row in sessions.items()
                                if row[left][key] is not None and row[right][key] is not None}) for key in keys}
    temp = OUT / 'metrics.tmp'
    temp.write_text(json.dumps({'sessions': sessions, 'summary': summary, 'paired': paired,
                                'wall_seconds': time.monotonic()-start}, indent=2, allow_nan=False))
    temp.replace(OUT / 'metrics.json')


if __name__ == '__main__':
    if sys.argv[1:] == ['--register']:
        print(json.dumps(register(), indent=2))
    else:
        main()
