"""Public-only, matched bounded-epoch motion-mask experiment."""
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source'))
import ronin_body_heading as heading
from data_phone_heading import centered_course_motion, fused_features_from_gyro
from review_score import score

PROJECT = Path(__file__).resolve().parents[4]
OUT = PROJECT / 'runs/fused_frame_ab'
FULL = PROJECT / 'runs/public_full'
CACHE = PROJECT / 'runs/public_validation'
DATA = PROJECT / 'data/public/sequences'
SEED = 2601
UPDATES = 128
EPOCHS = 2


def masked_loss(pred, target, mask):
    distances = torch.linalg.vector_norm(pred - target, dim=-1)
    return (distances * mask).sum() / mask.sum().clamp_min(1)


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(arms, epoch, names, training, started):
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
    atomic_json(OUT/f'epoch-{epoch}.json',dict(epoch=epoch,summary=summary,paired=paired,
                delta_B_minus_A=deltas,coverage=coverage,sessions=sessions,training=training,
                wall_seconds=time.monotonic()-started))
    atomic_json(OUT/'status.json',dict(last_scored_epoch=epoch,plan_epochs=EPOCHS,metrics=f'epoch-{epoch}.json'))
    (OUT/'HANDOFF.md').write_text(f'# Public training-frame A/B\n\nMatched epochs scored: {epoch} of {EPOCHS}. '
        f'Each bounded epoch is {UPDATES} Adam updates per arm. See epoch-{epoch}.json for paired scores, coverage, '
        f'training losses and elapsed time. B minus A: {deltas}. '
        'This short validation-only probe does not establish a generalization gain or authorize a full retrain.\n')
    print(f'Epoch {epoch} scored: {summary}; B minus A {deltas}',flush=True)


def options():
    return SimpleNamespace(batch_size=2,layer_size=200,layers=3,cache_path=None,step_size=1000,window_size=1000)


def main():
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    train = (FULL/'train.txt').read_text().split()
    val = (FULL/'val.txt').read_text().split()
    assert len(set(train)) == 72 and len(set(val)) == 16 and not set(train).intersection(val)
    assert val == (CACHE/'val.txt').read_text().split()
    checkpoint = PROJECT/'runs/motion_mask_ab/B-2.pt'
    approved = json.loads((FULL/'review/validation-protocol.json').read_text())['checkpoints']
    state = torch.load(checkpoint,map_location='cpu',weights_only=False)
    assert state['epoch']==2 and state['updates']==256
    arms = {}
    for key in ('A','B'):
        model = heading.get_model(options(),heading_norm=True,weights=[1.,.2])
        model.load_state_dict(state['model'])
        opt = torch.optim.Adam(model.parameters(),lr=.0003)
        opt.load_state_dict(copy.deepcopy(state['optimizer']))
        for group in opt.param_groups:
            group['lr'] = .0003
        arms[key] = model,opt
    atomic_json(OUT/'protocol.json',dict(seed=SEED,epochs=EPOCHS,updates_per_arm=UPDATES,
        batch_size=2,lr=.0003,checkpoint_sha256=sha(checkpoint),train_frames={'A':'gyro_yaw','B':'anchored_fused'},
        inference_frame='gyro_yaw',tau_seconds=60,
        resnet_checkpoint_sha256=approved[str(FULL/'resnet/checkpoints/checkpoint_8.pt')],
        train=train,val=val,command=[sys.executable,*sys.argv],
        cached_exports={n:{d:sha(CACHE/d/f'{n}_lstm_heading.npy') for d in ('velocity','course_7')} for n in val}))
    evaluate(arms,0,val,{},started)
    ds = heading.get_dataset(str(DATA),train,options(),dataset='public_course',mode='train')
    movement = []
    fused_features = []
    transform, ds.transform = ds.transform, None
    for index,name in enumerate(train):
        folder = DATA/name
        info=json.loads((folder/'info.json').read_text())
        frame=info.get('start_frame',0)
        fused_features.append(fused_features_from_gyro(ds.features[index],str(folder),frame,info['start_calibration']))
        with h5py.File(folder/'data.hdf5') as f:
            movement.append(centered_course_motion(f['pose/tango_pos'][frame:])[1])
    rng=np.random.default_rng(SEED)
    for epoch in range(1,EPOCHS+1):
        loss_log={key:[] for key in arms}
        manifest=[]
        for indices in rng.choice(len(ds),size=UPDATES*2,replace=False).reshape(-1,2):
            samples=[ds[int(i)] for i in indices]
            manifest.append([[int(i),int(sid),int(end)] for i,(_,_,_,sid,end) in zip(indices,samples)])
            xs = {'A': [], 'B': []}
            targets = []
            for feat, target, _, sid, end in samples:
                seed_state = np.random.get_state()
                a, y = transform(feat, target.copy())
                np.random.set_state(seed_state)
                b, other = transform(fused_features[sid][end-1000:end].copy(), target.copy())
                np.testing.assert_array_equal(y, other)
                xs['A'].append(a)
                xs['B'].append(b)
                targets.append(y)
            y = torch.from_numpy(np.stack(targets))
            mask=torch.from_numpy(np.stack([movement[sid][end-1000:end] for _,_,_,sid,end in samples]))
            for key,(model,opt) in arms.items():
                model.train()
                opt.zero_grad()
                pred,norm=model.normalize_values(model.network(torch.from_numpy(np.stack(xs[key]))))
                eligible = mask
                angle = masked_loss(pred,y,eligible)
                loss=angle+.2*norm
                if not torch.isfinite(loss):
                    raise ValueError(f'Non-finite training loss in {key}')
                loss.backward()
                opt.step()
                loss_log[key].append([loss.item(),angle.item(),norm.item(),eligible.float().mean().item()])
        atomic_json(OUT/f'samples-{epoch}.json',manifest)
        for key,(model,opt) in arms.items():
            tmp=OUT/f'{key}-{epoch}.tmp'
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,
                            updates=epoch*UPDATES,rng=rng.bit_generator.state,
                            python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state()),tmp)
            tmp.replace(OUT/f'{key}-{epoch}.pt')
        evaluate(arms,epoch,val,{k:dict(zip(('total','angular','norm','mask_coverage'),
                 np.mean(rows,axis=0).tolist())) for k,rows in loss_log.items()},started)


if __name__ == '__main__':
    main()
