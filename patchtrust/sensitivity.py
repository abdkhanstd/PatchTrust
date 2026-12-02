"""Sensitivity of PatchTrust to the loss weights lambda_1 and lambda_2 (one at a time, three seeds) and base
error on training and test images. Writes results/sens/summary.json.

Usage: python -m patchtrust.sensitivity
"""
import json
import os
import numpy as np

from .analysis import summarize
from .corruptions import SEEN

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
KEYS = ['clean', 'seen', 'heldout', 'clean_nfr', 'seen_nfr', 'seen_selfnfr', 'seen_ece', 'seen_aurc_q']


def get(d, n):
    r = json.load(open(os.path.join(d, n + '.json')))
    s = summarize(r)
    s['r_auroc'] = float(np.mean([r[f'{c}@{k}']['r_vs_base']['auroc'] for c in SEEN for k in (1, 2, 3)])) if 'r_vs_base' in r['clean'] else float('nan')
    s['r_ece'] = float(np.mean([r[f'{c}@{k}']['r_vs_base']['ece'] for c in SEEN for k in (1, 2, 3)])) if 'r_vs_base' in r['clean'] else float('nan')
    return s


def main():
    ev, se = os.path.join(ROOT, 'eval'), os.path.join(ROOT, 'sens')
    conf = [('A5', ev, 'default (0.2, 0.1)'), ('A5l1lo', se, 'lam1=0.05'), ('A5l1hi', se, 'lam1=0.8'),
            ('A4', ev, 'lam2=0'), ('A5l2lo', se, 'lam2=0.025'), ('A5l2hi', se, 'lam2=0.4')]
    out = {}
    for b in ['A0', 'A1']:
        ref = [get(ev, f'{b}_s{s}') for s in range(3)]
        dflt = [get(ev, f'{b}_A5_s{s}') for s in range(3)]
        for v, d, lab in conf:
            rs = [get(d, f'{b}_{v}_s{s}') for s in range(3)]
            o = {k: float(100 * np.mean([r[k] for r in rs])) for k in ['clean', 'seen', 'heldout', 'clean_nfr', 'r_auroc', 'r_ece']}
            for k in ['clean', 'seen', 'heldout']:
                o['gain_' + k] = [float(100 * (r[k] - q[k])) for r, q in zip(rs, ref)]
                o['vs_default_' + k] = [float(100 * (r[k] - q[k])) for r, q in zip(rs, dflt)]
            out[f'{b}|{lab}'] = o
            print(f'{b} {lab:18s}', ' '.join(f'{k}={o[k]:.2f}' for k in ['clean', 'seen', 'heldout', 'clean_nfr', 'r_auroc', 'r_ece']),
                  'd_default', ' '.join(f'{np.mean(o["vs_default_" + k]):+.2f}' for k in ['clean', 'seen', 'heldout']),
                  'min gain', ' '.join(f'{min(o["gain_" + k]):+.2f}' for k in ['clean', 'seen', 'heldout']))
    tg = json.load(open(os.path.join(se, 'train_gap.json')))
    for r in ['A1', 'A1cont', 'K1', 'K1cont']:
        for sp in ['train', 'test']:
            c = [100 * tg[f'{r}_s{s}|{sp}']['clean']['pix_err'] for s in range(3)]
            e = [100 * np.mean([tg[f'{r}_s{s}|{sp}'][k]['pix_err'] for k in SEEN]) for s in range(3)]
            m = [100 * np.mean([tg[f'{r}_s{s}|{sp}'][k]['miou'] for k in SEEN]) for s in range(3)]
            out[f'err|{r}|{sp}'] = {'clean': float(np.mean(c)), 'seen_s2': float(np.mean(e)), 'per_seed_seen': [float(x) for x in e], 'miou_seen_s2': float(np.mean(m))}
            print(r, sp, f'clean err {np.mean(c):.2f} seen@2 err {np.mean(e):.2f} mIoU {np.mean(m):.2f}')
    json.dump(out, open(os.path.join(se, 'summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
