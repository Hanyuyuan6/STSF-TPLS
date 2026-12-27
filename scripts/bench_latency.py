"""Inference time of one measurement sequence (batch 1, warm-up, CUDA-synchronized).

  python -m scripts.bench_latency
      STSF and SPIFS against reconstructing first (HSI, ADMM-L1), end to end. Random weights, needs a GPU.
      The Hadamard matrix, the DCT basis and the ADMM inverse are loaded once and not timed.
  python -m scripts.bench_latency --ckpt checkpoints/rev_carvana_tpls_s42/best.pth [--device cpu]
      one trained network
"""
import argparse
import time

import numpy as np
import torch

import src.models as models
from src.reconstruction.cs import _ensure_A_MN, _soft_threshold_t, dct_2d_matrix
from src.utils.checkpoint import load_checkpoint
from src.utils.config_parser import load_config
from src.utils.ghost_patterns import get_hadamard_matrix

IMG, M, WARMUP, RUNS = 128, 512, 50, 200
N = IMG * IMG


def build(cfg, device):
    return getattr(models, cfg["model"]["name"])(**cfg["model"]["params"]).eval().to(device)


@torch.no_grad()
def timeit(name, fn, device):
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    for _ in range(WARMUP):
        fn()
    ms = []
    for _ in range(RUNS):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ms.append((time.perf_counter() - t0) * 1e3)
    print(f"{name:28s} mean {np.mean(ms):7.2f} ms   median {np.median(ms):7.2f}   std {np.std(ms):5.2f}   p90 {np.percentile(ms, 90):7.2f}")
    return np.mean(ms)


def to_unit(img):
    lo, hi = img.amin(dim=[1, 2], keepdim=True), img.amax(dim=[1, 2], keepdim=True)
    return ((img - lo) / (hi - lo + 1e-8)).unsqueeze(1)


def compare():
    device = "cuda"
    stsf, spifs, segmenter = (build(load_config(f"rev_carvana_{m}"), device) for m in ("tpls", "fcn", "traditional"))
    y = torch.randn(1, M, device=device)
    H = torch.from_numpy(get_hadamard_matrix(N, M)).float().to(device)
    patterns = torch.from_numpy(_ensure_A_MN(get_hadamard_matrix(N, M), IMG)).float().to(device)
    Psi = torch.from_numpy(dct_2d_matrix(IMG)).float().to(device)
    A = patterns @ Psi
    At, Psi_t = A.t().contiguous(), Psi.t().contiguous()
    inverse = torch.linalg.inv(torch.eye(M, device=device) + A @ At)

    def hsi():
        img = (y @ H).view(1, IMG, IMG)
        return to_unit(img - img.mean(dim=[1, 2], keepdim=True))

    def admm(steps=100, l1=0.01):  # rho = 1
        z = torch.zeros(1, N, device=device)
        u = torch.zeros_like(z)
        for _ in range(steps):
            v = z - u
            alpha = v + ((y - v @ At) @ inverse) @ A
            z = _soft_threshold_t(alpha + u, l1)
            u = u + alpha - z
        return to_unit((alpha @ Psi_t).view(1, IMG, IMG))

    print(torch.cuda.get_device_name(0))
    base = timeit("STSF", lambda: stsf(y), device)
    for name, fn in (("SPIFS", lambda: spifs(y)), ("HSI, then segment", lambda: segmenter(hsi())),
                     ("ADMM-L1, then segment", lambda: segmenter(admm()))):
        print(f"{'':28s} {timeit(name, fn, device) / base:.2f}x STSF")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="time this trained network only")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--allow_unsafe_pickle", action="store_true",
                    help="allow weights_only=False only for a checkpoint you independently trust")
    args = ap.parse_args()
    if not args.ckpt:
        torch.backends.cudnn.benchmark = True
        return compare()
    ck = load_checkpoint(args.ckpt, map_location="cpu", allow_unsafe_pickle=args.allow_unsafe_pickle)
    cfg = ck["config"]
    model = build(cfg, args.device)
    model.load_state_dict(ck["model_state_dict"])
    x = torch.randn(1, cfg["data"]["bucket_size"], device=args.device)
    timeit(cfg["model"]["name"], lambda: model(x), args.device)


if __name__ == "__main__":
    main()
