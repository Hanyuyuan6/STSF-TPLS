# -*- coding: utf-8 -*-
"""Bucket computation on the GPU.

Replaces the per-sample Phi @ vec(img) product of `base_dataset.__getitem__` by a batched GPU call;
random augmentation changes the images every epoch, so the buckets cannot be cached.

    bucket_raw  = patterns @ vec(img)                                    # (M,) per sample
    bucket_norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

Runs in fp32 outside autocast and, without noise, matches the CPU result to allclose < 1e-4. With noise,
sigma uses torch's std (ddof=1) and base_dataset numpy's (ddof=0), a difference of +0.0085 dB.
"""
import torch

from src.utils.ghost_patterns import get_hadamard_matrix_cached


def build_phi(img_size, bucket_size, device, dtype=torch.float32, perm_seed=None):
    """First M = bucket_size rows of the Hadamard matrix for N = img_size^2 pixels, (M, N), on device.

    perm_seed selects the row permutation of the acquisition-order ablation (ghost_patterns.get_hadamard_matrix).
    """
    phi = get_hadamard_matrix_cached(int(img_size) * int(img_size), int(bucket_size), perm_seed)  # numpy (M, N)
    return torch.from_numpy(phi).to(device=device, dtype=dtype)


def compute_bucket_gpu(image, phi, eps=1e-8, noise_snr_db=None, noise_ref='full'):
    """Min-max normalized buckets of a batch: image (B,1,H,W) in [0,1] and phi (M, H*W) -> (B, M).

    noise_snr_db adds Gaussian measurement noise to the raw bucket, sigma = std(ref) * 10^(-SNR/20) per sample.
    noise_ref: 'full' takes the std over all M coefficients, which row 0 (DC) dominates on natural images;
    'ac' takes rows 1..M-1 and gives an SNR that is comparable across datasets.
    """
    B = image.size(0)
    flat = image.reshape(B, -1).to(phi.dtype)        # (B, H*W)
    raw = flat @ phi.t()                             # (B, M)
    if noise_snr_db is not None:
        ref = raw[:, 1:] if noise_ref == 'ac' else raw
        sigma = ref.std(dim=1, keepdim=True) * (10.0 ** (-float(noise_snr_db) / 20.0))
        raw = raw + sigma * torch.randn_like(raw)
    mn = raw.amin(dim=1, keepdim=True)
    mx = raw.amax(dim=1, keepdim=True)
    return (raw - mn) / (mx - mn + eps)
