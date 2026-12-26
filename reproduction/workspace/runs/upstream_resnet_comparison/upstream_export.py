"""Export upstream model's own velocity on the shared window-center grid."""
from pathlib import Path
import sys
import numpy as np
import torch

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'upstream/source'))
from data_glob_speed import GlobSpeedSequence
from ronin_resnet import get_model

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
checkpoint = Path(sys.argv[1])
data = Path(sys.argv[2])
out = root / 'upstream_velocity'
out.mkdir(exist_ok=True)
model = get_model('resnet18')
model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])
model.eval()
with torch.inference_mode():
    for name in (root/'val.txt').read_text().split():
        seq = GlobSpeedSequence(str(data/name), grv_only=True)
        feat = torch.from_numpy(seq.features[:-1].astype(np.float32))
        starts = np.arange(0, len(feat)-200, 10)
        values = np.concatenate([
            model(torch.stack([feat[i:i+200].T for i in batch])).numpy()
            for batch in np.array_split(starts, (len(starts)+31)//32)
        ])
        v = np.column_stack([np.interp(np.arange(len(feat)), starts+100, values[:, j]) for j in range(2)])
        np.save(out/f'{name}.npy', v.astype(np.float32))
        print(f'{name}: exported {len(v)} velocity samples', flush=True)
