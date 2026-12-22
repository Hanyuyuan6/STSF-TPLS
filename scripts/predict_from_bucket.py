import argparse
import logging
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat

import src.models as models
from src.utils.checkpoint import load_checkpoint

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def _safe_minmax_norm(x: np.ndarray) -> np.ndarray:
    """Normalize a 1-D array to [0,1]; NaN and inf become 0."""
    x = np.asarray(x, dtype=np.float32).squeeze()
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if x.ndim != 1:
        raise ValueError(f"Expected a 1-D bucket vector, got shape {x.shape}")
    xmin, xmax = float(x.min()), float(x.max())
    denom = max(xmax - xmin, 1e-8)
    return (x - xmin) / denom


def load_bucket(path: str, M: int, mat_key: str | None = None) -> np.ndarray:
    """Read a bucket signal from a .npy/.txt/.mat file as a normalized 1-D vector of length M.

    A .mat file with several suitable vectors needs mat_key, so that an all-positive bucket is not
    taken for a differential one.
    """
    ext = os.path.splitext(path)[-1].lower()

    if ext == '.npy':
        b = np.load(path)
    elif ext == '.txt':
        b = np.loadtxt(path)
    elif ext == '.mat':
        mat = loadmat(path)
        candidates = {}
        for key, value in mat.items():
            if key.startswith('__'):
                continue
            array = np.asarray(value).squeeze()
            if array.ndim == 1 and array.size >= M:
                candidates[key] = array
        if mat_key is not None:
            if mat_key not in mat:
                available = sorted(key for key in mat if not key.startswith('__'))
                raise ValueError(f"MAT key {mat_key!r} not found; available keys: {available}")
            selected = np.asarray(mat[mat_key]).squeeze()
            if selected.ndim != 1 or selected.size < M:
                raise ValueError(
                    f"MAT key {mat_key!r} has shape {selected.shape}; expected a 1-D vector "
                    f"with at least {M} values")
            b = selected[:M]
        elif len(candidates) == 1:
            b = next(iter(candidates.values()))[:M]
        elif len(candidates) > 1:
            desc = ', '.join(f"{key}:{value.size}" for key, value in candidates.items())
            raise ValueError(
                f"Ambiguous MAT file: multiple bucket vectors are usable ({desc}). "
                "Pass --mat_key explicitly (real differential captures normally use d_B).")
        else:
            raise ValueError(f"No suitable 1-D bucket signal found in the MAT file (length >={M})")
    else:
        raise ValueError("Only .npy/.txt/.mat files are supported")

    b = np.asarray(b).squeeze()
    if b.ndim != 1:
        raise ValueError(f"The bucket signal that was read is not 1-D, shape={b.shape}")
    if b.shape[0] < M:
        raise ValueError(f"Bucket signal too short: {b.shape[0]} < expected {M}")
    if b.shape[0] > M:
        b = b[:M]

    b = _safe_minmax_norm(b)
    return b


def main():
    parser = argparse.ArgumentParser(description="Inference straight from a bucket signal (bucket-type models only)")
    parser.add_argument('--bucket_path', type=str, required=True, help="path to the bucket-signal file (.npy/.txt/.mat)")
    parser.add_argument('--ckpt_path', type=str, required=True, help="path to the model weights .pth")
    parser.add_argument('--save_path', type=str, default='./seg_pred.png', help="path the prediction is saved to")
    parser.add_argument('--threshold', type=float, default=None, help="binary threshold, None falls back to the config default")
    parser.add_argument('--mat_key', type=str, default=None,
                        help="MAT variable to load; required when several vectors fit (normally d_B for differential captures)")
    parser.add_argument('--allow_unsafe_pickle', action='store_true',
                        help='allow weights_only=False only for a checkpoint you independently trust')
    args = parser.parse_args()

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ckpt = load_checkpoint(
        args.ckpt_path, map_location=device, allow_unsafe_pickle=args.allow_unsafe_pickle)
    cfg = ckpt['config']
    Model = getattr(models, cfg['model']['name'])
    model = Model(**cfg['model']['params']).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    if getattr(model, 'input_type', 'bucket') != 'bucket':
        raise RuntimeError("This script only supports bucket-type models; use the matching script for non-bucket models.")

    M = int(cfg['data']['bucket_size'])
    num_classes = int(cfg['data']['classes'])

    b = load_bucket(args.bucket_path, M, mat_key=args.mat_key)
    x = torch.from_numpy(b).float().unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        if isinstance(out, dict) and 'logits' in out:
            logits = out['logits']
        else:
            logits = out  # the model returns the logits directly

        if num_classes == 1:
            thr = args.threshold if args.threshold is not None else float(cfg['inference']['threshold'])
            pred = (torch.sigmoid(logits) > thr).long().squeeze(1).cpu().numpy()
            pred_img = (pred[0] * 255).astype(np.uint8)
        else:
            pred = torch.argmax(logits, dim=1).cpu().numpy()
            scale = 255 // max(1, num_classes - 1)  # spread the class indices over 0-255
            pred_img = (pred[0].astype(np.uint8) * scale)

    Image.fromarray(pred_img).save(save_path)
    logging.info(f"Result saved to: {save_path}")


if __name__ == '__main__':
    main()
