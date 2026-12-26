"""Run the public-only upstream benchmark in stages with durable local logs."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
project = root.parents[1]
data = project/'data/public/sequences'
out = root/'train_upstream'
started = time.monotonic()
env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MPLBACKEND='Agg',
           PYTHONUNBUFFERED='1', MPLCONFIGDIR=str(root/'matplotlib'),
           NUMBA_CACHE_DIR=str(root/'numba'))
commands = []

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def status(stage, **fields):
    tmp = root/'status.tmp'
    tmp.write_text(json.dumps(dict(stage=stage, elapsed_s=time.monotonic()-started, **fields), indent=2))
    tmp.replace(root/'status.json')

def run(stage, command, cwd):
    commands.append(command)
    (root/'commands.json').write_text(json.dumps(commands, indent=2))
    status(stage)
    with (root/f'{stage}.log').open('a') as log:
        proc = subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        status('failed', failed_stage=stage, exit_code=proc.returncode)
        raise SystemExit(proc.returncode)

train, val = ((root/f'{x}.txt').read_text().split() for x in ('train','val'))
assert len(set(train)) == 72 and len(set(val)) == 16 and len(set(train+val)) == 88
assert (root/'val.txt').read_bytes() == (project/'runs/public_validation/val.txt').read_bytes()
gyro = project/'runs/public_full/resnet/checkpoints/checkpoint_8.pt'
lstm = project/'runs/fused_frame_ab/A-2.pt'
(root/'protocol.json').write_text(json.dumps({'upstream_source':'805b7f0','seed':2026,'epochs':9,
    'training_stride':100,'training_batch':16,'train':train,'validation':val,
    'gyro_resnet_sha256':sha(gyro),'gyro_lstm_sha256':sha(lstm),
    'ensemble_policy':'1,000-frame reset, equal unit-vector weights, gyro ResNet interval distance'}, indent=2))
bootstrap = ('import sys,runpy,torch,numpy,random;random.seed(2026);numpy.random.seed(2026);'
             'torch.manual_seed(2026);torch.set_num_threads(4);torch.set_num_interop_threads(1);'
             'sys.argv=sys.argv[1:];sys.path.insert(0,"source");runpy.run_path(sys.argv[0],run_name="__main__")')
run('training', [sys.executable,'-c',bootstrap,'source/ronin_resnet.py','--mode','train','--dataset','ronin',
    '--cpu','--arch','resnet18','--train_list',str(root/'train.txt'),'--val_list',str(root/'val.txt'),
    '--root_dir',str(data),'--out_dir',str(out),'--epochs','9','--step_size','100','--batch_size','16'],root/'upstream')
best = max((p for p in (out/'checkpoints').glob('checkpoint_*.pt')
            if p.stem.rsplit('_',1)[-1].isdigit()), key=lambda p:int(p.stem.rsplit('_',1)[-1]))
(root/'selected.json').write_text(json.dumps({'path':str(best),'sha256':sha(best)},indent=2))
run('upstream_export',[sys.executable,str(root/'upstream_export.py'),str(best),str(data)],project)
run('comparison',[sys.executable,str(root/'compare.py')],project)
status('complete', metrics='metrics.json')
