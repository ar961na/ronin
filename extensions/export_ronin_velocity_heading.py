"""RoNIN ResNet velocity -> walking-direction "heading", in the heading-net file format.

Runs a trained `ronin_resnet.py` model on 200-sample windows ending at every `stride`-th
frame (DenseSequenceDataset convention: window [i-200, i) predicts the velocity at i),
interpolates the velocity to every frame, smooths it over 1 s and takes its direction,
held while the predicted speed is below 0.3 m/s. Writes <out>/<session>_lstm_heading.npy =
[pred unit vector (2), body-heading GT (2)] on the PhoneHeadingSequence frames, so
`eval_heading.py` scores it on exactly the frames of the heading networks.
The input frame follows --ori_mode like the heading net (default game_rv).
"""
import argparse
import os
import sys
from os import path as osp

import numpy as np
import torch

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), '..', 'source'))
from data_phone_heading import PublicCourseSequence  # noqa: E402
from ronin_resnet import get_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', required=True)
    ap.add_argument('--test_list', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--data_dir', default='data/conv')
    ap.add_argument('--public_course', action='store_true', help='use the calibrated public RoNIN gyro-yaw frame')
    ap.add_argument('--raw_root', default='data/raw')
    ap.add_argument('--window', type=int, default=200)
    ap.add_argument('--batch_size', type=int, default=128, help='inference windows per batch')
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--ori_mode', default='game_rv')
    ap.add_argument('--fuse_tau', type=float, default=60.0)
    ap.add_argument('--mag_offset_deg', type=float, default=0.0)
    ap.add_argument('--fuse_init', default='mag')
    ap.add_argument('--mag_gate_b', type=float, default=float('inf'))
    ap.add_argument('--mag_gate_dip', type=float, default=float('inf'))
    ap.add_argument('--mag_innov_deg', type=float, default=float('inf'))
    ap.add_argument('--save_velocity', action='store_true', help='also write <session>_vel.npy (per-frame velocity)')
    ap.add_argument('--align', default='end', choices=['end', 'center'],
                    help='time stamp of a window prediction: end (window [i-W, i) -> i; used until §28) or center '
                         '(-> i - W/2; §28: the trained net predicts the window-mean velocity, the end stamp lags 0.5 s)')
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    net = get_model('resnet18')
    net.load_state_dict(torch.load(a.model_path, map_location='cpu', weights_only=False)['model_state_dict'])
    net.eval().to(dev)
    for name in [s.strip() for s in open(a.test_list) if s.strip()]:
        seq = PublicCourseSequence(osp.join(a.data_dir, name), grv_only=True)
        feat, targ = seq.features[:-1].astype(np.float32), seq.targets[:-1]
        n, W = len(feat), a.window
        idx = np.arange(W, n, a.stride)
        x = torch.from_numpy(feat)
        vel = []
        with torch.no_grad():
            for i in range(0, len(idx), a.batch_size):
                xb = torch.stack([x[j - W:j].T for j in idx[i:i + a.batch_size]]).to(dev)
                vel.append(net(xb).cpu().numpy())
        vel = np.concatenate(vel)
        t_pred = idx - (W // 2 if a.align == 'center' else 0)
        v = np.stack([np.interp(np.arange(n), t_pred, vel[:, k]) for k in range(2)], 1)
        if a.save_velocity:
            np.save(osp.join(a.out_dir, '%s_vel.npy' % name), v.astype(np.float32))
        k = np.ones(200) / 200
        vs = np.stack([np.convolve(v[:, c], k, 'same') for c in range(2)], 1)
        moving = np.linalg.norm(vs, axis=1) > 0.3
        hold = np.where(moving, np.arange(n), 0)
        np.maximum.accumulate(hold, out=hold)
        hold[:np.argmax(moving)] = np.argmax(moving)
        u = vs[hold] / np.maximum(np.linalg.norm(vs[hold], axis=1, keepdims=True), 1e-9)
        np.save(osp.join(a.out_dir, '%s_lstm_heading.npy' % name), np.concatenate([u, targ], 1).astype(np.float32))
        err = np.degrees(np.arccos(np.clip((u * targ).sum(1), -1, 1)))
        print('%s mean %.1f deg' % (name, err.mean()), flush=True)


if __name__ == '__main__':
    main()
