"""Compare the three velocity pipelines on the same public validation recordings."""
import json
from pathlib import Path
import sys
import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
FUSED = PROJECT/'runs/fused_frame_ab'
sys.path.insert(0,str(FUSED/'code/extensions'))
from mask_ab import heading, options, score, atomic_json
sys.path.insert(0,str(ROOT/'upstream/source'))
from metric import compute_ate_rte


def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)


def trajectory(intervals, ref):
    predicted = np.r_[np.zeros((1,2)),np.cumsum(intervals,axis=0)]
    ate,rte = compute_ate_rte(predicted,ref-ref[0],pred_per_min=60)
    return dict(trajectory_rmse_m=float(ate*np.sqrt(2)),ronin_ate_1hz_m=float(ate),
                ronin_rte60_1hz_m=float(rte))


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    model = heading.get_model(options(),heading_norm=True,weights=[1.,.2])
    model.load_state_dict(torch.load(FUSED/'A-2.pt',map_location='cpu',weights_only=False)['model'])
    model.eval()
    cache = PROJECT/'runs/public_validation/velocity'
    data = PROJECT/'data/public/sequences'
    names = (ROOT/'val.txt').read_text().split()
    if len(set(names)) != 16:
        raise ValueError('Expected 16 unique validation recordings')
    sessions = {}
    with torch.inference_mode():
        for name in names:
            folder = data/name
            start = json.loads((folder/'info.json').read_text()).get('start_frame',0)
            with h5py.File(folder/'data.hdf5') as f:
                ts,xy=f['synced/time'][start:],f['pose/tango_pos'][start:,:2]
            up = np.load(ROOT/'upstream_velocity'/f'{name}.npy')
            gyro = np.load(cache/f'{name}_vel.npy')
            ds = heading.get_dataset(str(data),[name],options(),dataset='public_course',mode='test')
            seq,_ = ds.get_test_seq(0)
            x = torch.from_numpy(seq)
            count = x.shape[1]//1000
            windows = x[:,:count*1000].reshape(count,1000,6)
            chunks=[]
            for w in windows.split(8):
                if len(w):
                    model.network.batch_size=len(w)
                    chunks.append(model.forward_predict(w)[0].reshape(-1,2).numpy())
            model.network.batch_size=1
            if count*1000 < x.shape[1]:
                chunks.append(model.forward_predict(x[:,count*1000:])[0][0].numpy())
            course=np.concatenate(chunks)
            gyro_direction=np.load(cache/f'{name}_lstm_heading.npy')[:,:2]
            combined=unit(unit(course)+unit(gyro_direction))
            edges=np.arange(0,len(ts),200)
            end=edges[-1]
            dt=np.diff(ts[:end+1])
            displacements={}
            for arm,v in [('upstream',up),('gyro_resnet',gyro)]:
                if v.shape!=(len(ts)-1,2) or not np.isfinite(v).all() or not (np.diff(ts)>0).all():
                    raise ValueError(f'{name}: malformed timeline or velocity')
                displacements[arm]=(v[:end]*dt[:,None]).reshape(-1,200,2).sum(axis=1)
            directions={'upstream':unit(displacements['upstream']), 'gyro_resnet':unit(displacements['gyro_resnet']),
                        'gyro_ensemble':unit(combined[:end].reshape(-1,200,2).mean(axis=1))}
            displacements['gyro_ensemble']=directions['gyro_ensemble']*np.linalg.norm(displacements['gyro_resnet'],axis=1)[:,None]
            shared=np.logical_and.reduce([np.linalg.norm(h,axis=1)>1e-9 for h in directions.values()])
            rows={}
            for arm,h in directions.items():
                sample_heading=np.zeros_like(gyro)
                sample_heading[:end]=np.repeat(h,200,axis=0)
                rows[arm]=score(ts,xy,up if arm=='upstream' else gyro,sample_heading,shared)
                rows[arm].update(trajectory(displacements[arm],xy[edges]))
            sessions[name]=rows
            atomic_json(ROOT/'progress.json',{'completed':len(sessions),'sessions':sessions})
            print(name,flush=True)
    metrics=('moving_course_deg','drift120_deg','trajectory_rmse_m','ronin_ate_1hz_m','ronin_rte60_1hz_m')
    summary={variant:{metric:float(np.mean([row[variant][metric] for row in sessions.values()
             if row[variant][metric] is not None])) for metric in metrics} for variant in directions}
    paired={}
    rng=np.random.default_rng(2026)
    for left,right in [('gyro_resnet','upstream'),('gyro_ensemble','upstream'),('gyro_ensemble','gyro_resnet')]:
        paired[f'{left}_minus_{right}']={}
        for metric in metrics:
            values={name: row[left][metric]-row[right][metric] for name,row in sessions.items()
                    if row[left][metric] is not None and row[right][metric] is not None}
            groups=[np.array([value for name,value in values.items() if name.split('_')[0]==subject])
                    for subject in sorted({name.split('_')[0] for name in values})]
            draws=rng.integers(len(groups),size=(2000,len(groups)))
            bs=[np.concatenate([groups[i] for i in draw]).mean() for draw in draws]
            paired[f'{left}_minus_{right}'][metric]={'mean':float(np.mean(list(values.values()))),
                  'subject_bootstrap_95':np.quantile(bs,[.025,.975]).tolist(),'per_recording':values}
    atomic_json(ROOT/'metrics.json',dict(summary=summary,paired=paired,sessions=sessions))
    (ROOT/'HANDOFF.md').write_text('# Public upstream ResNet comparison\n\n'
        'Completed on 16 validation recordings with matched 1 Hz positions, start reference, and time coverage. '
        'Both ResNets integrate their own vector velocities. The course-only ensemble uses the gyro ResNet distance. '
        'The upstream reproduction uses a matched nine-epoch budget, training stride and batch size. '
        'See protocol.json, selected.json, logs and metrics.json.\n\n'+json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
