"""Fine-tune a course LSTM with a moving-block heading drift loss."""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np
import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import ronin_body_heading as rbh  # noqa: E402

FS = 200
BLOCK = 10 * FS


def drift_loss(pred, targ, moving, lag_min, lag_max):
    """pred, targ: B x T x 2 (sin, cos); moving: B x T bool. Returns (loss, number of pairs)."""
    B, T, _ = pred.shape
    nb = T // BLOCK
    p, t, m = pred[:, :nb * BLOCK], targ[:, :nb * BLOCK], moving[:, :nb * BLOCK].float()
    # error phasor pred * conj(targ) with (sin, cos) = (imag, real) of exp(i h): re = cos(dh), im = sin(dh)
    re = p[..., 1] * t[..., 1] + p[..., 0] * t[..., 0]
    im = p[..., 0] * t[..., 1] - p[..., 1] * t[..., 0]
    m = m.view(B, nb, BLOCK)
    zr = (re.view(B, nb, BLOCK) * m).sum(2)
    zi = (im.view(B, nb, BLOCK) * m).sum(2)
    nz = torch.sqrt(zr ** 2 + zi ** 2 + 1e-6)          # eps inside the sqrt: finite gradient for empty blocks
    zr, zi = zr / nz, zi / nz
    ok = m.mean(2) > 0.5                                                  # B x nb
    i, j = torch.triu_indices(nb, nb, offset=1, device=pred.device)
    lag = (j - i) * 10
    sel = (lag >= lag_min) & (lag <= lag_max)
    i, j = i[sel], j[sel]
    valid = (ok[:, i] & ok[:, j]).float()
    chord = torch.sqrt((zr[:, j] - zr[:, i]) ** 2 + (zi[:, j] - zi[:, i]) ** 2 + 1e-12)
    n = valid.sum()
    return (chord * valid).sum() / n.clamp_min(1.0), n


def losses(net, feat, targ, vel, a):
    out = net.network(feat)
    head, norm_err = net.normalize_values(out)
    speed = torch.norm(vel, dim=2)
    l_abs = net.mse_of_2dvec(head, targ, net.get_moving_mask(speed, rbh._min_moving_speed))
    l_drift, n = drift_loss(head, targ, speed > a.moving_speed, a.lag_min_s, a.lag_max_s)
    total = l_abs + a.w_norm * norm_err + a.lam * l_drift
    return total, torch.stack([l_abs, norm_err, l_drift]).detach(), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=None, help='checkpoint to fine-tune from (stock course net); none = scratch')
    ap.add_argument('--train_list', required=True)
    ap.add_argument('--val_list', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--data_dir', default='data/conv')
    ap.add_argument('--raw_root', default='data/raw')
    ap.add_argument('--target', default='course')
    ap.add_argument('--layer_size', type=int, default=200)
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--window_s', type=float, default=120)
    ap.add_argument('--step_s', type=float, default=30)
    ap.add_argument('--batch_size', type=int, default=12)
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--w_norm', type=float, default=0.2)
    ap.add_argument('--lag_min_s', type=float, default=50)
    ap.add_argument('--lag_max_s', type=float, default=110)
    ap.add_argument('--moving_speed', type=float, default=0.3)
    ap.add_argument('--num_workers', type=int, default=3)
    ap.add_argument('--device', default='cuda:0')
    a, unknown = ap.parse_known_args()
    extra = {}
    for k in range(0, len(unknown), 2):
        extra[unknown[k].lstrip('-')] = unknown[k + 1]

    kwargs = {'dataset': 'public_course', 'heading_norm': True, 'raw_root': a.raw_root, 'target': a.target,
              'use_scheduler': True, 'weights': [1.0, a.w_norm], **extra}
    args = argparse.Namespace(
        batch_size=a.batch_size, cache_path=None, config=None, continue_from=a.init, data_dir=a.data_dir,
        device=a.device, epochs=a.epochs, feature_sigma=0.001, layer_size=a.layer_size, layers=a.layers, lr=a.lr,
        mode='train', num_workers=a.num_workers, out_dir=a.out_dir, save_interval=5, step_size=int(a.step_s * FS),
        target_sigma=0.0, train_list=a.train_list, val_list=a.val_list, window_size=int(a.window_s * FS),
        drift={k: getattr(a, k) for k in ('lam', 'w_norm', 'lag_min_s', 'lag_max_s', 'moving_speed', 'window_s',
                                           'step_s', 'init')})
    os.makedirs(osp.join(a.out_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(osp.join(a.out_dir, 'logs'), exist_ok=True)
    rbh.write_config(args, **kwargs)

    t0 = time.time()
    tr = rbh.get_dataset_from_list(a.data_dir, a.train_list, args, mode='train', **kwargs)
    va = rbh.get_dataset_from_list(a.data_dir, a.val_list, args, mode='val', **kwargs)
    tl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, drop_last=True, num_workers=a.num_workers,
                    persistent_workers=a.num_workers > 0)
    vl = DataLoader(va, batch_size=a.batch_size, shuffle=False, drop_last=True, num_workers=a.num_workers,
                    persistent_workers=a.num_workers > 0)
    if len(tl) == 0 or len(vl) == 0:
        raise ValueError('Training and validation must each contain at least one full batch of drift windows')
    print('data loaded %.0fs: train %d windows, val %d' % (time.time() - t0, len(tr), len(va)), flush=True)

    dev = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    rbh._device = dev
    net = rbh.get_model(args, **kwargs).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=False)['model_state_dict'])
    opt = torch.optim.Adam(net.parameters(), a.lr)
    sched = ReduceLROnPlateau(opt, 'min', patience=4, factor=0.5)
    log = open(osp.join(a.out_dir, 'logs', 'log.txt'), 'w')

    def run(loader, train):
        net.train(train)
        acc, tot, nb = np.zeros(3), 0.0, 0
        with torch.set_grad_enabled(train):
            for feat, targ, vel, _, _ in loader:
                feat, targ, vel = feat.to(dev), targ.to(dev), vel.to(dev)
                total, parts, _ = losses(net, feat, targ, vel, a)
                if train:
                    opt.zero_grad()
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                acc += parts.cpu().numpy()
                tot += float(total.detach())
                nb += 1
        return tot / max(nb, 1), acc / max(nb, 1)

    best = np.inf
    v0, p0 = run(vl, False)
    print('epoch -1 (init) val %.4f abs %.4f norm %.4f drift %.4f (%.2f deg)' % (v0, *p0, np.degrees(p0[2])),
          flush=True)
    log.write('-1 nan %.5f %.5f %.5f %.5f\n' % (v0, *p0))
    for ep in range(a.epochs):
        t0 = time.time()
        trl, tp = run(tl, True)
        vlo, vp = run(vl, False)
        sched.step(vlo)
        line = 'epoch %d %.0fs lr %.1e train %.4f (abs %.4f drift %.4f) val %.4f abs %.4f norm %.4f drift %.4f ' \
               '(%.2f deg)' % (ep, time.time() - t0, opt.param_groups[0]['lr'], trl, tp[0], tp[2], vlo, *vp,
                               np.degrees(vp[2]))
        print(line, flush=True)
        log.write('%d %.5f %.5f %.5f %.5f %.5f\n' % (ep, trl, vlo, *vp))
        log.flush()
        state = {'model_state_dict': net.state_dict(), 'epoch': ep, 'loss': trl, 'val': vlo,
                 'optimizer_state_dict': opt.state_dict()}
        if vlo < best:
            best = vlo
            torch.save(state, osp.join(a.out_dir, 'checkpoints', 'checkpoint_%d.pt' % ep))
            print('  best -> checkpoint_%d.pt' % ep, flush=True)
    torch.save(state, osp.join(a.out_dir, 'checkpoints', 'checkpoint_latest.pt'))
    json.dump({'best_val': best}, open(osp.join(a.out_dir, 'done.json'), 'w'))


if __name__ == '__main__':
    main()
