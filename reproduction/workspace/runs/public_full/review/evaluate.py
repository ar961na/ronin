"""Score four course predictors on identical public recordings and ResNet distances."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def score(ts, xy, velocity, heading, shared=None):
    if (ts.ndim != 1 or xy.shape != (len(ts), 2) or velocity.shape != (len(ts)-1, 2)
            or heading.shape != velocity.shape or not all(np.isfinite(a).all() for a in (ts, xy, velocity, heading))
            or not np.all(np.diff(ts) > 0)):
        raise ValueError("Malformed recording timeline, reference, velocity or heading")
    # Each prediction labels a sample. Integrate complete one-second intervals only.
    edges = np.arange(0, len(ts), 200)
    count = len(edges) - 1
    if count < 1:
        raise ValueError('Recording is shorter than one complete interval')
    end = edges[-1]
    dt = np.diff(ts[:end + 1])
    ref = np.diff(xy[edges], axis=0)
    displacement = (velocity[:end] * dt[:, None]).reshape(count, 200, 2).sum(axis=1)
    distance = np.linalg.norm(displacement, axis=1)
    unit = heading[:end].reshape(count, 200, 2).mean(axis=1)
    norm = np.linalg.norm(unit, axis=1)
    valid = norm > 1e-9
    unit[valid] /= norm[valid, None]
    unit[~valid] = 0
    pred = unit * distance[:, None]
    moving = np.linalg.norm(ref, axis=1) > 0.3 * np.diff(ts[edges])
    error = np.angle((unit[:, 0] + 1j * unit[:, 1]) * (ref[:, 0] - 1j * ref[:, 1]))
    matched = moving & valid if shared is None else moving & valid & shared
    eligible = matched[120:] & matched[:-120]
    changes = error[120:] - error[:-120]
    drift = np.abs(np.angle(np.exp(1j * changes[eligible])))
    delta = np.cumsum(pred - ref, axis=0)
    return {
        'moving_course_deg': float(np.degrees(abs(error[matched])).mean()) if matched.any() else None,
        'drift120_deg': float(np.degrees(drift).mean()) if drift.size else None,
        'moving_intervals': int(moving.sum()),
        'valid_moving_intervals': int((moving & valid).sum()),
        'matched_moving_intervals': int(matched.sum()),
        'drift_pairs': int(drift.size),
        'trajectory_rmse_m': float(np.sqrt(np.mean(np.sum(delta * delta, axis=1)))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    variants = ('velocity', 'course', 'drift', 'ensemble')
    for name in variants:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    sessions = {}
    for name in args.split.read_text().split():
        folder = args.data / name
        start = json.loads((folder / 'info.json').read_text()).get('start_frame', 0)
        with h5py.File(folder / 'data.hdf5') as f:
            ts = f['synced/time'][start:]
            xy = f['pose/tango_pos'][start:, :2]
        velocity = np.load(args.velocity / f'{name}_vel.npy')
        if len(velocity) != len(ts) - 1 or not np.all(np.diff(ts) > 0):
            raise ValueError(f'{name}: invalid velocity timeline')
        sessions[name] = {}
        headings = {}
        for variant in variants:
            prediction = np.load(getattr(args, variant) / f'{name}_lstm_heading.npy')
            if len(prediction) != len(velocity) or not np.isfinite(prediction[:, :2]).all():
                raise ValueError(f'{name}: invalid {variant} predictions')
            headings[variant] = prediction[:, :2]
        frames = ((len(ts) - 1) // 200) * 200
        shared = np.logical_and.reduce([
            np.linalg.norm(h[:frames].reshape(-1, 200, 2).mean(axis=1), axis=1) > 1e-9
            for h in headings.values()
        ])
        for variant, heading in headings.items():
            sessions[name][variant] = score(ts, xy, velocity, heading, shared)
    summary = {}
    for variant in variants:
        rows = [v[variant] for v in sessions.values()]
        summary[variant] = {}
        for metric in ('moving_course_deg', 'drift120_deg', 'trajectory_rmse_m'):
            values = [row[metric] for row in rows if row[metric] is not None]
            summary[variant][metric] = {'mean': float(np.mean(values)) if values else None,
                                        'eligible_sessions': len(values)}
    paired = {}
    for key, left, right, metric in (
        ('tuned_minus_course_drift_deg', 'drift', 'course', 'drift120_deg'),
        ('ensemble_minus_resnet_rmse_m', 'ensemble', 'velocity', 'trajectory_rmse_m'),
    ):
        differences = {name: row[left][metric] - row[right][metric] for name, row in sessions.items()
                       if row[left][metric] is not None and row[right][metric] is not None}
        paired[key] = {'mean': float(np.mean(list(differences.values()))) if differences else None,
                       'sessions': differences}
    args.output.write_text(json.dumps({'summary': summary, 'sessions': sessions, 'paired': paired}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
