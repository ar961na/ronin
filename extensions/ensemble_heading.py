"""Average the heading predictions of several models (unit vectors, renormalised).

Usage: ensemble_heading.py <out_dir> <pred_dir> [<pred_dir> ...] [--gt_from_first]
Reads every <session>_lstm_heading.npy present in all pred dirs; writes the same format.
"""
import os
import sys
from os import path as osp

import numpy as np

args = [x for x in sys.argv[1:] if x != '--gt_from_first']
gt_from_first = '--gt_from_first' in sys.argv          # members with different targets (facing vs course): keep the first's GT
out, dirs = args[0], args[1:]
os.makedirs(out, exist_ok=True)
names = set.intersection(*[{f for f in os.listdir(d) if f.endswith('_lstm_heading.npy')} for d in dirs])
for f in sorted(names):
    arrs = [np.load(osp.join(d, f)) for d in dirs]
    for a in arrs[1:]:
        assert gt_from_first or np.allclose(a[:, 2:4], arrs[0][:, 2:4]), 'GT differs for %s' % f
    p = np.mean([a[:, :2] / np.maximum(np.linalg.norm(a[:, :2], axis=1, keepdims=True), 1e-9)
                 for a in arrs], axis=0)
    p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-9)
    np.save(osp.join(out, f), np.concatenate([p, arrs[0][:, 2:4]], 1).astype(np.float32))
print('%d sessions -> %s' % (len(names), out))
