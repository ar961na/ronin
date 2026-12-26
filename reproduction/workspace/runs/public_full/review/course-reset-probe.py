import json
from pathlib import Path
import numpy as np
import torch
from data_phone_heading import PublicCourseSequence, PublicGyroYawSpeedSequence
from model_temporal import LSTMSeqNetwork
from evaluate import score

torch.set_num_threads(5)
root = Path('runs/public_validation')
names = (root / 'val.txt').read_text().split()
net = LSTMSeqNetwork(6, 2, 1, 'cpu', lstm_size=200, lstm_layers=3)
state = torch.load('runs/public_full/course/checkpoints/checkpoint_7.pt', map_location='cpu', weights_only=False)
net.load_state_dict({k.removeprefix('network.'): v for k,v in state['model_state_dict'].items()})
net.eval()
results = {}
with torch.inference_mode():
    for name in names:
        folder = Path('data/public/sequences') / name
        seq = PublicCourseSequence()
        seq.load(str(folder))
        speed = PublicGyroYawSpeedSequence()
        speed.load(str(folder))
        assert np.array_equal(seq.features, speed.features)
        saved = np.load(root / 'course_7' / f'{name}_lstm_heading.npy')
        x = torch.as_tensor(seq.features[:len(saved)], dtype=torch.float32).unsqueeze(0)
        reset = torch.cat([net(piece) for piece in x.split(1000, dim=1)], dim=1)
        reset = torch.nn.functional.normalize(reset, dim=2)[0].numpy()
        vel = np.load(root / 'velocity' / f'{name}_vel.npy')
        results[name] = {label: score(seq.ts, seq.gt_pos[:, :2], vel, heading) for label, heading in
                         [('whole', saved[:, :2]), ('reset', reset), ('resnet', np.load(root / 'velocity' / f'{name}_lstm_heading.npy')[:, :2])]}
        print(name, *(round(row['moving_course_deg'], 2) for row in results[name].values()), flush=True)
Path('runs/public_full/review/course-reset-diagnostic.json').write_text(json.dumps(results, indent=2)+'\n')
for k in ('whole','reset','resnet'):
    print(k,{m:float(np.mean([r[k][m] for r in results.values() if r[k][m] is not None])) for m in ['moving_course_deg','drift120_deg','trajectory_rmse_m']})
