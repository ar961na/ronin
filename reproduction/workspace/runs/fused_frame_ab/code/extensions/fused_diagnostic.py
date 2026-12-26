from mask_ab import OUT, heading, options, score, DATA, CACHE, atomic_json, fused_features_from_gyro
import json
import numpy as np
import h5py
import time
import torch

def fused_diagnostic(arms, epoch, names, training, started):
    sessions = {}
    for name in names:
        folder = DATA / name
        frame = json.loads((folder / 'info.json').read_text()).get('start_frame', 0)
        with h5py.File(folder / 'data.hdf5') as f:
            ts, xy = f['synced/time'][frame:], f['pose/tango_pos'][frame:, :2]
        velocity = np.load(CACHE / 'velocity' / f'{name}_vel.npy')
        resnet = np.load(CACHE / 'velocity' / f'{name}_lstm_heading.npy')[:, :2]
        predictions = {'resnet': resnet}
        with torch.inference_mode():
            for key, (model, _) in arms.items():
                ds = heading.get_dataset(str(DATA), [name], options(), dataset='public_course', mode='test')
                feat, _ = ds.get_test_seq(0)
                info = json.loads((folder / 'info.json').read_text())
                feat = fused_features_from_gyro(feat[0], str(folder), frame, info['start_calibration'])[None]
                model.eval()
                model.network.batch_size = 1
                prediction, _ = model.forward_predict(torch.from_numpy(feat))
                model.network.batch_size = 2
                predictions[key] = prediction[0].numpy()
        end = ((len(ts)-1)//200)*200
        shared = np.logical_and.reduce([
            np.linalg.norm(x[:end].reshape(-1,200,2).mean(axis=1),axis=1)>1e-9 for x in predictions.values()
        ])
        sessions[name] = {key:score(ts,xy,velocity,x,shared) for key,x in predictions.items()}
    keys = ('moving_course_deg','drift120_deg','trajectory_rmse_m')
    def mean(values):
        return float(np.mean(values)) if values else None
    summary = {arm:{k:mean([r[arm][k] for r in sessions.values() if r[arm][k] is not None]) for k in keys}
               for arm in ('resnet','A','B')}
    paired = {k:{name:r['B'][k]-r['A'][k] for name,r in sessions.items()
                 if r['A'][k] is not None and r['B'][k] is not None} for k in keys}
    deltas = {k:mean(list(v.values())) for k,v in paired.items()}
    coverage = {arm:{k:sum(r[arm][k] for r in sessions.values()) for k in
                    ('moving_intervals','valid_moving_intervals','matched_moving_intervals','drift_pairs')}
                for arm in summary}
    atomic_json(OUT/'fused-inference-epoch-2.json',dict(epoch=epoch,inference_frame='anchored_fused',
                summary=summary,paired=paired,delta_B_minus_A=deltas,coverage=coverage,sessions=sessions,
                wall_seconds=time.monotonic()-started))
    print(f'Fused inference diagnostic: {summary}; B minus A {deltas}',flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    arms = {}
    for key in ('A','B'):
        model = heading.get_model(options(), heading_norm=True, weights=[1.,.2])
        state = torch.load(OUT/f'{key}-2.pt', map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        arms[key] = model, None
    names = json.loads((OUT/'protocol.json').read_text())['val']
    fused_diagnostic(arms, 2, names, {}, time.monotonic())
