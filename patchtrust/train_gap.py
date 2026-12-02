"""Base-model error on the training and the test images (clean and seen corruptions at severity 2).

Usage: python -m patchtrust.train_gap --runs runs --out train_gap.json
"""
import argparse
import json
import os
import numpy as np
import torch

from .corruptions import SEEN
from .data import FixedCorrupted, IGNORE, make_dataset
from .evaluate import load_model
from .models import normalize
from .metrics import per_image_iu, miou_from
from .data import NUM_CLASSES


@torch.no_grad()
def score(model, ds, device):
    I, U, err, n = 0, 0, 0, 0
    for x, y in torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4):
        x, y = normalize(x.to(device)), y.to(device)
        p = model(x)['final'].argmax(1)
        v = y != IGNORE
        i, u, _, _ = per_image_iu(p, y, NUM_CLASSES)
        I = I + i.sum(0).cpu().numpy()
        U = U + u.sum(0).cpu().numpy()
        err += ((p != y) & v).sum().item()
        n += v.sum().item()
    return {'miou': float(miou_from(I, U)[0]), 'pix_err': err / n, 'n_err': err, 'n_pix': n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default='train_gap.json')
    ap.add_argument('--data', default=os.path.expanduser('~/patchtrust/data'))
    a = ap.parse_args()
    dev = torch.device('cuda')
    res = {}
    for ds_name, root, names in [('camvid', 'CamVid', ['A1', 'A1cont', 'A1_A5', 'A1_A2']),
                                 ('kitti', 'kitti_sem', ['K1', 'K1cont', 'K1_A5', 'K1_A2'])]:
        for r in names:
            for s in range(3):
                base = os.path.join(a.runs, f'{r.split("_")[0]}_s{s}', 'best.pt')
                m = load_model(os.path.join(a.runs, f'{r}_s{s}', 'best.pt'), base, device=dev)
                for split in ['train', 'test']:
                    d = make_dataset(ds_name, os.path.join(a.data, root), split)
                    out = {'clean': score(m, FixedCorrupted(d), dev)}
                    for c in SEEN:
                        out[c] = score(m, FixedCorrupted(d, c, 2), dev)
                    res[f'{r}_s{s}|{split}'] = out
                    sm = np.mean([out[c]['miou'] for c in SEEN])
                    se = np.mean([out[c]['pix_err'] for c in SEEN])
                    print(f'{r}_s{s} {split} clean {out["clean"]["miou"]:.4f} err {out["clean"]["pix_err"]:.4f} '
                          f'seen@2 {sm:.4f} err {se:.4f}', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
