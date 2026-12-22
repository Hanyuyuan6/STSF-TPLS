import os, random, numpy as np, torch


def seed_everything(seed=42):
    """Seed all random sources and use deterministic algorithms."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    # makes cuBLAS deterministic; a value set by the user is kept
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: some operators, e.g. the backward pass of bilinear upsampling, have no deterministic version
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seed_worker(worker_id):
    """DataLoader worker init; with a seeded generator, shuffling and augmentation are reproducible."""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
