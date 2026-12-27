"""Tests of the bucket computation and the measurement noise (src/utils/bucket.py).

`compute_bucket_gpu` is compared with an independent implementation of the formula in its docstring.

Run:  pytest tests/ -v          (CPU only; the GPU test needs CUDA)
"""
import numpy as np
import pytest
import torch

from src.utils.bucket import build_phi, compute_bucket_gpu
from src.utils.ghost_patterns import get_hadamard_matrix

IMG, M = 32, 64  # N=1024 is a power of two
N = IMG * IMG
SEED = 1234


def _img(batch=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(batch, 1, IMG, IMG, generator=g)


def _reference_bucket(image, phi, noise_snr_db=None, noise_ref='full', eps=1e-8, seed=None,
                      return_raw=False):
    """The formula of bucket.py's docstring:

        bucket_raw  = Φ · vec(img)
        sigma       = std(ref) · 10^(-SNR/20)      ref = raw[:,1:] if 'ac' else raw
        raw        += sigma · N(0,1)               # before normalisation
        bucket_norm = (raw - min) / (max - min + eps)     # per sample

    return_raw stops before the normalisation, so a caller can recover the noise that was
    actually drawn (noisy_raw - clean_raw). Without it the min-max hides the draw.
    """
    raw = image.reshape(image.size(0), -1).to(phi.dtype) @ phi.t()
    if noise_snr_db is not None:
        ref = raw[:, 1:] if noise_ref == 'ac' else raw
        sigma = ref.std(dim=1, keepdim=True) * (10.0 ** (-float(noise_snr_db) / 20.0))
        if seed is not None:
            torch.manual_seed(seed)
        raw = raw + sigma * torch.randn_like(raw)
    if return_raw:
        return raw
    mn = raw.amin(dim=1, keepdim=True)
    mx = raw.amax(dim=1, keepdim=True)
    return (raw - mn) / (mx - mn + eps)


def test_forward_matches_closed_form():
    """build_phi returns the shipped Hadamard matrix, and row 0 (DC) sums the image."""
    phi = build_phi(IMG, M, 'cpu')
    x = _img()
    ref = torch.from_numpy(get_hadamard_matrix(N, M).astype(np.float32))
    assert torch.allclose(phi, ref, atol=0), 'build_phi must hand back the canonical Φ'
    raw = x.reshape(x.size(0), -1) @ phi.t()
    assert torch.allclose(raw[:, 0], x.reshape(x.size(0), -1).sum(1), atol=1e-3)  # DC row


def test_clean_bucket_matches_independent_reference():
    """Without noise the result equals the formula."""
    phi = build_phi(IMG, M, 'cpu')
    x = _img(batch=4, seed=1)
    assert torch.allclose(compute_bucket_gpu(x, phi), _reference_bucket(x, phi), atol=1e-6)


def test_normalisation_is_per_sample_minmax():
    """Each sample is normalized on its own, so every row contains exactly 0 and 1."""
    out = compute_bucket_gpu(_img(batch=3), build_phi(IMG, M, 'cpu'))
    assert torch.allclose(out.amin(1), torch.zeros(3), atol=1e-6)
    assert torch.allclose(out.amax(1), torch.ones(3), atol=1e-4)


@pytest.mark.parametrize('snr', [40, 30, 20, 10])
@pytest.mark.parametrize('ref_mode', ['ac', 'full'])
def test_noisy_bucket_matches_independent_reference(snr, ref_mode):
    """The noise level follows 10^(-SNR/20), and 'ac' leaves out row 0."""
    phi = build_phi(IMG, M, 'cpu')
    x = _img(batch=8, seed=2)
    torch.manual_seed(SEED)
    got = compute_bucket_gpu(x, phi, noise_snr_db=snr, noise_ref=ref_mode)
    exp = _reference_bucket(x, phi, noise_snr_db=snr, noise_ref=ref_mode, seed=SEED)
    assert torch.allclose(got, exp, atol=1e-6), f'max|Δ|={(got - exp).abs().max():.2e}'


def test_ac_and_full_references_actually_differ():
    """Natural-image buckets are dominated by DC, so sigma('full') is well above sigma('ac')."""
    phi = build_phi(IMG, M, 'cpu')
    x = _img(batch=8, seed=5)
    torch.manual_seed(SEED)
    ac = compute_bucket_gpu(x, phi, noise_snr_db=20, noise_ref='ac')
    torch.manual_seed(SEED)
    full = compute_bucket_gpu(x, phi, noise_snr_db=20, noise_ref='full')
    assert not torch.allclose(ac, full, atol=1e-4), "'ac' and 'full' must not coincide"
    raw = x.reshape(x.size(0), -1) @ phi.t()
    assert float((raw.std(1) / raw[:, 1:].std(1)).mean()) > 1.05  # DC dominates


def test_realised_snr_equals_nominal():
    """The injected noise, noisy_raw - clean_raw, has the nominal SNR."""
    phi = build_phi(IMG, M, 'cpu')
    x = _img(batch=64, seed=3)
    clean_raw = _reference_bucket(x, phi, return_raw=True)
    for nominal in (40, 30, 20, 10):
        noisy_raw = _reference_bucket(x, phi, noise_snr_db=nominal, noise_ref='ac',
                                      seed=SEED, return_raw=True)
        drawn = noisy_raw - clean_raw  # the injected noise
        realised = float((20 * torch.log10(clean_raw[:, 1:].std(1) / drawn.std(1))).mean())
        assert abs(realised - nominal) < 1.0, f'nominal {nominal} dB -> realised {realised:.2f}'


def test_noise_is_injected_before_normalisation():
    """Noise is added before the min-max, so every row still spans exactly [0,1]."""
    phi = build_phi(IMG, M, 'cpu')
    x = _img(batch=8, seed=7)
    torch.manual_seed(SEED)
    noisy = compute_bucket_gpu(x, phi, noise_snr_db=0, noise_ref='ac')
    assert torch.allclose(noisy.amin(1), torch.zeros(8), atol=1e-6)
    assert torch.allclose(noisy.amax(1), torch.ones(8), atol=1e-4)
    assert (noisy - compute_bucket_gpu(x, phi)).abs().max() > 0.05


def test_degenerate_input_hits_the_eps_guard():
    """An all-zero image gives max == min; the eps keeps the result finite."""
    phi = build_phi(IMG, M, 'cpu')
    raw = torch.zeros(1, N) @ phi.t()
    assert float(raw.amax() - raw.amin()) == 0.0, 'premise: this input really is degenerate'
    out = compute_bucket_gpu(torch.zeros(1, 1, IMG, IMG), phi)
    assert torch.isfinite(out).all(), 'eps guard must keep a degenerate sample finite'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_cpu_gpu_parity_at_the_documented_tolerance():
    """CPU and CUDA agree to allclose < 1e-4."""
    x = _img(batch=4, seed=11)
    cpu = compute_bucket_gpu(x, build_phi(IMG, M, 'cpu'))
    gpu = compute_bucket_gpu(x.cuda(), build_phi(IMG, M, 'cuda')).cpu()
    assert torch.allclose(cpu, gpu, atol=1e-4), f'max|Δ|={(cpu - gpu).abs().max():.2e}'
