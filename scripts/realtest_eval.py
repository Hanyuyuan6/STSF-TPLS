# -*- coding: utf-8 -*-
"""Evaluation on measurements from the optical bench: MNIST digit "1", test index 8 of MNISTSegDataset.

Reads the DMD captures B_STSF-TPLS_MNIST_image_000008_run00{1,2}.mat from --real_dir (keys: B raw
bipolar, d_B differential). They are not in the repository; supply your own (see README).

Three pipelines, with the preprocessing of base_dataset.py / bucket.py / predict_from_bucket.py:
  STSF   = GRUUNetPP (checkpoints/rev_mnist_tpls_m512_s42), bucket = minmax(d_B[:512])
  SPIFS  = FCNUNetPP (checkpoints/rev_mnist_fcn_m512_s42),  bucket = minmax(d_B[:512])
  TA-HSI = tradgi reconstruction of d_B[:512] -> ta_mnist_hsi segmenter

The bucket models are trained on `patterns @ image` with patterns in {+1,-1}, whose physical analog is the
differential bucket d_B, not the all-positive B.

Ground truth: digit > 0, resized to 128 (nearest), > 127; see build_gt(). fg IoU is the IoU of the
positive class. sim_upper runs the same pipelines on the simulated, noise-free measurement of the same
image, which isolates the gap between simulation and hardware.

Usage (needs the checkpoints listed in CKPT under checkpoints/):
  python -m scripts.realtest_eval --real_dir path/to/captures --out_dir realtest_out
Outputs: <out_dir>/{metrics.json, <run>_<method>_mask.png, <run>_<method>_recon.png, montage.png}
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.predict_from_bucket import _safe_minmax_norm  # noqa: E402
from src.utils.ghost_patterns import get_hadamard_matrix  # noqa: E402
from src.reconstruction import trad_gi_recon                       # noqa: E402
import src.models as models                                        # noqa: E402
import torchvision                                                 # noqa: E402

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG = 128
N = IMG * IMG
M = 512
# Defaults, overridable on the CLI. Without .mat captures under --real_dir, only the simulated
# upper bound is reported.
OUT = ROOT / 'realtest_out'
REAL = ROOT / 'test'

CKPT = {  # method -> checkpoint directory (the *best*.pth inside is loaded)
    'STSF':   'rev_mnist_tpls_m512_s42',
    'SPIFS':  'rev_mnist_fcn_m512_s42',
    'TA_HSI': 'ta_mnist_hsi_s42',
}


def find_pth(dirname):
    d = ROOT / 'checkpoints' / dirname
    cands = sorted(glob.glob(str(d / '*best*.pth'))) or sorted(glob.glob(str(d / '*.pth')))
    if not cands:
        raise FileNotFoundError(f'no .pth under {d}')
    return cands[0]


def load_model(dirname):
    pth = find_pth(dirname)
    ck = torch.load(pth, map_location=DEV, weights_only=True)
    cfg = ck['config']
    Model = getattr(models, cfg['model']['name'])
    m = Model(**cfg['model']['params']).to(DEV).eval()
    sd = ck['model_state_dict'] if 'model_state_dict' in ck else ck
    m.load_state_dict(sd)
    thr = float(cfg.get('inference', {}).get('threshold', 0.5))
    itype = getattr(m, 'input_type', 'bucket')
    return m, thr, itype, cfg['model']['name'], pth


def seg_logits(model, x):
    out = model(x)
    return out['logits'] if isinstance(out, dict) else out


def build_gt():
    """Image and ground-truth mask of MNISTSegDataset test index 8.

    The test pool keeps linspace(0, 9999, 2000).round() of the 10000 test digits, so index 8 is
    torchvision index 40, a "1" (torchvision's own test[8] is a "5").
    """
    ds = torchvision.datasets.MNIST(str(ROOT / 'data_rev' / '_mnist_raw'), train=False, download=True)
    sel = np.linspace(0, len(ds) - 1, 2000).round().astype(int)  # same subsampling as MNISTSegDataset
    orig_idx = int(sel[8])
    pil, label = ds[orig_idx]                            # PIL 'L' 28x28
    print(f'[GT] dataset test idx 8 -> torchvision idx {orig_idx}')
    arr28 = np.array(pil)
    img128 = np.array(pil.resize((IMG, IMG), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    mpil = Image.fromarray(((arr28 > 0).astype(np.uint8) * 255), mode='L')
    mpil = mpil.resize((IMG, IMG), Image.Resampling.NEAREST)
    gt = (np.array(mpil) > 127).astype(np.uint8)
    return img128, gt, int(label)


def fg_iou(pred, gt):
    p = pred.astype(bool); g = gt.astype(bool)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    return float(inter) / float(union + 1e-8)


def read_dB(matpath):
    md = loadmat(str(matpath))
    if 'd_B' not in md:
        raise KeyError(f'{matpath} has no d_B (keys={[k for k in md if not k.startswith("__")]})')
    v = np.asarray(md['d_B']).squeeze().astype(np.float32)
    if v.ndim != 1 or v.shape[0] < M:
        raise ValueError(f'd_B bad shape {v.shape}')
    return v[:M]  # raw differential bucket, first M rows


def predict_bucket(model, thr, bucket_raw_M):
    b = _safe_minmax_norm(bucket_raw_M)  # (M,), min-max normalized as in training
    x = torch.from_numpy(b).float().unsqueeze(0).to(DEV)  # (1, M)
    with torch.no_grad():
        lg = seg_logits(model, x)
        mask = (torch.sigmoid(lg) > thr).long().squeeze(1)[0].cpu().numpy().astype(np.uint8)
    return mask


def predict_ta(model, thr, bucket_raw_M, phi):
    rec = trad_gi_recon(phi, bucket_raw_M[None, :], IMG, DEV)  # (1,1,H,W) in [0,1]
    recimg = rec[0, 0]
    rt = torch.from_numpy(recimg[None, None]).float().to(DEV)
    with torch.no_grad():
        lg = seg_logits(model, rt)
        mask = (torch.sigmoid(lg) > thr).long().squeeze(1)[0].cpu().numpy().astype(np.uint8)
    return mask, recimg


def main():
    global OUT, REAL
    ap = argparse.ArgumentParser(description='Real-hardware MNIST digit-1 eval (STSF / SPIFS / TA-HSI).')
    ap.add_argument('--real_dir', default=str(REAL),
                    help='directory holding the real-hardware .mat captures (gitignored; supply your own)')
    ap.add_argument('--out_dir', default=str(OUT), help='where to write masks / recons / metrics.json')
    args = ap.parse_args()
    REAL, OUT = Path(args.real_dir), Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    img128, gt, label = build_gt()
    Image.fromarray((gt * 255).astype(np.uint8)).save(OUT / 'gt_mask.png')
    Image.fromarray((img128 * 255).astype(np.uint8)).save(OUT / 'target_img.png')
    print(f'[GT] MNISTSegDataset test idx 8, label={label} '
          f'gt_fg_pct={100*gt.mean():.2f}%')

    phi = get_hadamard_matrix(N, M).astype(np.float32)  # (M, N)
    sim_bucket = (phi @ img128.reshape(-1)).astype(np.float32)  # (M,)

    models_loaded = {}
    for meth, dirn in CKPT.items():
        mdl, thr, itype, name, pth = load_model(dirn)
        models_loaded[meth] = (mdl, thr, itype)
        print(f'[ckpt] {meth}: {name} input_type={itype} thr={thr}  <- {Path(pth).name}')

    runs = {'sim': sim_bucket}
    for rk in ('run001', 'run002'):
        p = REAL / f'B_STSF-TPLS_MNIST_image_000008_{rk}.mat'
        if p.exists():
            runs[rk] = read_dB(p)
        else:
            print(f'[skip] {rk}: {p} not found — pass --real_dir to point at your captures')
    if len(runs) < 2:
        print('[warn] no real capture found; only the simulated upper bound will be reported')

    results = {}
    masks = {}
    for rk, bucket in runs.items():
        results[rk] = {}
        masks[rk] = {}
        for meth, (mdl, thr, itype) in models_loaded.items():
            if meth == 'TA_HSI':
                mask, rec = predict_ta(mdl, thr, bucket, phi)
                Image.fromarray((rec * 255).clip(0, 255).astype(np.uint8)).save(OUT / f'{rk}_{meth}_recon.png')
            else:
                mask = predict_bucket(mdl, thr, bucket)
            iou = fg_iou(mask, gt)
            results[rk][meth] = round(iou, 4)
            masks[rk][meth] = mask
            Image.fromarray((mask * 255).astype(np.uint8)).save(OUT / f'{rk}_{meth}_mask.png')
            print(f'  {rk:7s} {meth:7s} fg_IoU={iou:.4f}  pred_fg%={100*mask.mean():.2f}')

    # IoU between the masks of the two captures, per method; undefined with a single capture
    pair = {}
    if 'run001' in masks and 'run002' in masks:
        for meth in CKPT:
            m1, m2 = masks['run001'][meth], masks['run002'][meth]
            inter = np.logical_and(m1.astype(bool), m2.astype(bool)).sum()
            union = np.logical_or(m1.astype(bool), m2.astype(bool)).sum()
            pair[meth] = round(float(inter) / float(union + 1e-8), 4)
        print(f'[pairIoU run001-vs-run002] {pair}')
    else:
        pair = None
        print('[pairIoU] skipped — needs both run001 and run002 in --real_dir')

    out = {
        'exp': 'real_hardware_mnist_image_000008_REBUILT',
        'gt': 'MNISTSegDataset test index 8 -> torchvision index 40 (digit-1); NOT literal torchvision test[8]',
        'gt_fg_pct': round(100 * float(gt.mean()), 2),
        'M': M, 'sr': f'{M/N:.3%}', 'img_size': IMG,
        'protocol': 'STSF/SPIFS=minmax(d_B[:512]); TA_HSI=tradgi(d_B[:512])->ta_mnist_hsi; natural-order Hadamard; clean training',
        'real': {k: v for k, v in results.items() if k != 'sim'},
        'sim_upper': results['sim'],
        'pairIoU_run001_run002': pair,
    }
    (OUT / 'metrics.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print('\n[SAVED]', OUT / 'metrics.json')
    print(json.dumps(out, indent=2, ensure_ascii=False))

    # montage: one row per capture found on disk plus sim; cols = GT | STSF | SPIFS | TA_HSI
    order = ['STSF', 'SPIFS', 'TA_HSI']
    rows = [rk for rk in ('run001', 'run002', 'sim') if rk in masks]
    tiles = []
    for rk in rows:
        rowtiles = [(gt * 255).astype(np.uint8)]
        for meth in order:
            rowtiles.append((masks[rk][meth] * 255).astype(np.uint8))
        tiles.append(np.hstack(rowtiles))
    Image.fromarray(np.vstack(tiles)).save(OUT / 'montage.png')
    print('[SAVED]', OUT / 'montage.png', f'(rows {"/".join(rows)}; cols GT|{"|".join(order)})')


if __name__ == '__main__':
    main()
