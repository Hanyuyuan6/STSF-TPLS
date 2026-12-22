"""Hadamard pattern generation utilities"""

import numpy as np
import functools
import logging


@functools.lru_cache(maxsize=32)
def get_hadamard_matrix_cached(N, M, perm_seed=None):
    """Cached get_hadamard_matrix; perm_seed is part of the cache key."""
    return get_hadamard_matrix(N, M, perm_seed)


def get_hadamard_matrix(N, M, perm_seed=None):
    """First M rows of the natural-order Hadamard matrix.

    Args:
        N: number of image pixels
        M: number of measurements (bucket_size)
        perm_seed: if given, permutes the M rows with RandomState(perm_seed) (acquisition-order ablation)

    Returns:
        (M, N) numpy array

    Training and evaluation, on CPU and GPU, all take Phi from here.
    """
    if not isinstance(N, (int, np.integer)) or N <= 0 or N & (N - 1):
        raise ValueError(
            f"N must be a positive power of two so the returned rows remain orthogonal; got {N!r}"
        )
    if not isinstance(M, (int, np.integer)) or not 1 <= M <= N:
        raise ValueError(f"M must be an integer satisfying 1 <= M <= N; got M={M!r}, N={N!r}")
    n = int(N)

    # Natural (Sylvester) order: H[r,c] = (-1)^popcount(r & c). Only the M requested rows are built;
    # the full matrix would take about 1 GiB at N=16384.
    if n <= 2 ** 8:
        uint, shifts = np.uint8, (4, 2, 1)
    elif n <= 2 ** 16:
        uint, shifts = np.uint16, (8, 4, 2, 1)
    elif n <= 2 ** 32:
        uint, shifts = np.uint32, (16, 8, 4, 2, 1)
    else:
        uint, shifts = np.uint64, (32, 16, 8, 4, 2, 1)
    parity = np.bitwise_and(
        np.arange(M, dtype=uint)[:, None], np.arange(N, dtype=uint)[None, :])
    for shift in shifts:
        parity ^= parity >> shift
    H_sub = 1.0 - 2.0 * (parity & 1).astype(np.float32)

    # own RNG, so the global random state is untouched
    if perm_seed is not None:
        perm = np.random.RandomState(int(perm_seed)).permutation(M)
        H_sub = H_sub[perm]
        logging.info(f"Hadamard row permutation enabled: perm_seed={perm_seed} (M={M})")

    return H_sub.astype(np.float32)
