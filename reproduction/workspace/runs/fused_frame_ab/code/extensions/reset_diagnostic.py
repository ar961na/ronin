"""Validation-only ablation of inference state resets on the saved gyro-yaw arm."""
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
import torch

from mask_ab import OUT, DATA, CACHE, heading, options, score, atomic_json, sha


def main():
    torch.set_num_threads(4)
    root = OUT / 'reset-diagnostic'
    checkpoint = OUT / 'A-2.pt'
    selected = json.loads((OUT / 'protocol.json').read_text())
    names = selected['val']
    assert len(set(names)) == 16 and names == (CACHE / 'val.txt').read_text().split()
    model = heading.get_model(options(), heading_norm=True, weights=[1., .2])
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=False)['model'])
    model.eval()
    model.network.batch_size = 1
    window = 1000
    atomic_json(root / 'protocol.json', dict(checkpoint=str(checkpoint), sha256=sha(checkpoint),
                val=names, window=window, command=[sys.executable,*sys.argv],
                frame='gyro_yaw', tail='score final partial window with reset'))
    started = time.monotonic()
    sessions = {}
    with torch.inference_mode():
        for name in names:
            folder = DATA / name
            info = json.loads((folder / 'info.json').read_text())
            frame = info.get('start_frame', 0)
            dataset = heading.get_dataset(str(DATA), [name], options(), dataset='public_course', mode='test')
            seq, _ = dataset.get_test_seq(0)
            x = torch.from_numpy(seq)
            whole = model.forward_predict(x)[0][0].numpy()
            # Batch independent full windows, then process the partial tail.
            count = x.shape[1] // window
            full = x[:, :count*window].reshape(count, window, x.shape[-1])
            chunks = []
            for group in full.split(8):
                if len(group):
                    model.network.batch_size = len(group)
                    chunks.append(model.forward_predict(group)[0].reshape(-1, 2).numpy())
            model.network.batch_size = 1
            if count*window < x.shape[1]:
                chunks.append(model.forward_predict(x[:, count*window:])[0][0].numpy())
            reset = np.concatenate(chunks)
            with h5py.File(folder / 'data.hdf5') as f:
                ts, xy = f['synced/time'][frame:], f['pose/tango_pos'][frame:, :2]
            velocity = np.load(CACHE/'velocity'/f'{name}_vel.npy')
            resnet = np.load(CACHE/'velocity'/f'{name}_lstm_heading.npy')[:, :2]
            predictions = {'whole': whole, 'reset': reset, 'resnet': resnet}
            end = ((len(ts)-1)//200)*200
            shared = np.logical_and.reduce([
                np.linalg.norm(h[:end].reshape(-1,200,2).mean(axis=1),axis=1)>1e-9 for h in predictions.values()])
            sessions[name] = {key:score(ts,xy,velocity,h,shared) for key,h in predictions.items()}
            atomic_json(root/'progress.json', {'completed':len(sessions),'sessions':sessions})
    keys = ('moving_course_deg','drift120_deg','trajectory_rmse_m')
    def aggregate(values):
        return {'mean':float(np.mean(values)) if values else None,'n':len(values)}
    summary = {variant:{key:aggregate([row[variant][key] for row in sessions.values()
               if row[variant][key] is not None]) for key in keys} for variant in predictions}
    pairs = {key:{n:row['reset'][key]-row['whole'][key] for n,row in sessions.items()
                  if row['reset'][key] is not None and row['whole'][key] is not None} for key in keys}
    deltas = {key:aggregate(list(values.values())) for key,values in pairs.items()}
    atomic_json(root/'metrics.json',dict(summary=summary,paired=pairs,deltas=deltas,sessions=sessions,
                wall_seconds=time.monotonic()-started))
    print(json.dumps({'summary':summary,'reset_minus_whole':deltas},indent=2))


if __name__ == '__main__':
    main()
