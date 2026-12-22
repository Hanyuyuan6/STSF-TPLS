import os
import argparse
import logging
import re
import torch
from torch.utils.data import DataLoader

from src.utils.config_parser import load_config
from src.utils.seed import seed_everything, seed_worker
from src.datasets.dataset_factory import get_dataset
from src.utils.transforms import build_transforms
import src.models as models
import src.losses as losses
from src.trainer import SegmentationTrainer
from src.utils.model_validator import validate_model_architecture

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def _str_to_number(v):
    """Convert a numeric string to int or float; return anything else unchanged."""
    if isinstance(v, str):
        s = v.strip()
        if s.lstrip('-').isdigit():
            try:
                return int(s)
            except Exception:
                pass
        try:
            return float(s)
        except Exception:
            return v
    return v

def _map_numbers(obj):
    """Recursively convert numeric strings inside a dict or list into numbers"""
    if isinstance(obj, dict):
        return {k: _map_numbers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_map_numbers(x) for x in obj]
    return _str_to_number(obj)

def main(args):
    seed_everything(args.seed)

    cfg = load_config(args.config)

    if args.dataset:
        cfg['data']['dataset'] = args.dataset
    if args.epochs:
        cfg['training']['epochs'] = args.epochs
    if args.batch_size:
        cfg['training']['batch_size'] = args.batch_size
    if args.max_steps_per_epoch is not None:
        cfg['training']['max_steps_per_epoch'] = args.max_steps_per_epoch
    if args.refuse_existing_output:
        cfg['training']['refuse_existing_output'] = True

    cfg['training']['seed'] = args.seed
    run_label = args.run_label or f"seed{args.seed}"
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", run_label):
        raise ValueError("--run_label may contain only letters, digits, dot, underscore, and hyphen")
    if args.gradient_diagnostics_jsonl:
        cfg['training']['gradient_diagnostics'] = {
            'jsonl': args.gradient_diagnostics_jsonl,
            'run_label': run_label,
            'seed': args.seed,
            'stepwise_schedule': args.gradient_stepwise_schedule,
        }
    elif args.gradient_stepwise_schedule:
        raise ValueError("--gradient_stepwise_schedule requires --gradient_diagnostics_jsonl")

    # one checkpoint directory per seed
    cfg['training']['experiment_name'] = f"{cfg['training']['experiment_name']}_s{args.seed}"
    if args.run_label:
        cfg['training']['experiment_name'] += f"_{run_label}"

    # bucket_on_gpu: the trainer computes the buckets, so the dataset skips them
    bucket_on_gpu = bool(cfg['data'].get('bucket_on_gpu', False))

    # perm_seed and bucket_noise_snr_db are applied by the trainer on the GPU bucket path only.
    # With bucket_on_gpu=false they would be ignored, so such a config is refused.
    if not bucket_on_gpu:
        ignored = [k for k in ('perm_seed', 'bucket_noise_snr_db') if cfg['data'].get(k) is not None]
        if ignored:
            raise SystemExit(
                f"config sets {', '.join(ignored)} but bucket_on_gpu=false. Those settings are only "
                f"honoured on the GPU bucket path, so this run would silently ignore them. Set "
                f"data.bucket_on_gpu: true, or remove {', '.join(ignored)}.")

    logging.info("Config loaded successfully")

    aug_train = build_transforms(
        cfg.get('augmentation', {}).get('train', {}),
        cfg['data']['img_size']
    ) if cfg.get('augmentation', {}).get('train', {}).get('enable', False) else None

    aug_val = build_transforms(
        cfg.get('augmentation', {}).get('val', {}),
        cfg['data']['img_size']
    ) if cfg.get('augmentation', {}).get('val', {}).get('enable', False) else None

    from pathlib import Path
    base_root = str(Path(cfg['data']['train_dir']).parent)  # the data root is the parent of the train directory

    logging.info(f"Creating dataset: {cfg['data']['dataset']}")
    require_reconstruction_manifest = bool(
        cfg['data'].get('require_reconstruction_manifest', False)
        or str(cfg['training'].get('experiment_name', '')).startswith('ta_')
    )

    train_set = get_dataset(
        cfg['data']['dataset'],
        root_dir=base_root,
        bucket_size=cfg['data']['bucket_size'],
        img_size=cfg['data']['img_size'],
        num_classes=cfg['data']['classes'],
        mode='train',
        preload=cfg['data'].get('preload', False),
        augmentation=aug_train,
        transform=None,
        compute_bucket=not bucket_on_gpu,
        require_reconstruction_manifest=require_reconstruction_manifest,
    )

    val_set = get_dataset(
        cfg['data']['dataset'],
        root_dir=base_root,
        bucket_size=cfg['data']['bucket_size'],
        img_size=cfg['data']['img_size'],
        num_classes=cfg['data']['classes'],
        mode='val',
        preload=False,
        augmentation=aug_val,
        transform=None,
        compute_bucket=not bucket_on_gpu,
        require_reconstruction_manifest=require_reconstruction_manifest,
    )

    g = torch.Generator()
    g.manual_seed(args.seed)  # with seed_worker, makes the shuffle order reproducible

    train_loader = DataLoader(
        train_set,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        num_workers=cfg['data']['num_workers'],
        pin_memory=True,
        drop_last=True,
        persistent_workers=cfg['data']['num_workers'] > 0,
        worker_init_fn=seed_worker,
        generator=g
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=cfg['data']['num_workers'],
        pin_memory=True,
        persistent_workers=cfg['data']['num_workers'] > 0
    )

    logging.info(f"Train samples: {len(train_set)}")
    logging.info(f"Val samples: {len(val_set)}")

    device = torch.device(cfg['training']['device'] if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    Model = getattr(models, cfg['model']['name'])
    model = Model(**cfg['model']['params']).to(device)

    logging.info("Validating model architecture...")
    is_valid, msg = validate_model_architecture(
        model,
        cfg['data']['bucket_size'],
        cfg['data']['img_size'],
        cfg['data']['classes'],
        device
    )

    if not is_valid:
        logging.error(f"Model validation failed: {msg}")
        return
    else:
        logging.info(f"Model validation passed: {msg}")

    seg_cfg = cfg['training']['loss']['seg']
    SegLoss = getattr(losses, seg_cfg['name'])
    seg_criterion = SegLoss(**seg_cfg['params'])

    aux_cfg = cfg['training']['loss']['aux_recon']
    AuxLoss = getattr(losses, aux_cfg['name'])
    aux_criterion = AuxLoss(**aux_cfg['params'])

    lr = cfg['training'].get('learning_rate', 5e-4)
    wd = cfg['training'].get('weight_decay', 0.0)
    try:
        lr = float(lr)
    except Exception:
        raise ValueError(f"learning_rate must be numeric, got: {lr} (type: {type(lr)})")
    try:
        wd = float(wd)
    except Exception:
        raise ValueError(f"weight_decay must be numeric, got: {wd} (type: {type(wd)})")

    opt_params = _map_numbers(cfg['training'].get('optimizer_params', {}) or {})

    Optim = getattr(torch.optim, cfg['training']['optimizer'])
    optimizer = Optim(
        model.parameters(),
        lr=lr,
        weight_decay=wd,
        **opt_params
    )

    Schd = getattr(torch.optim.lr_scheduler, cfg['training']['scheduler'])
    schd_params = _map_numbers(cfg['training'].get('scheduler_params', {}) or {})
    scheduler = Schd(optimizer, **schd_params)

    trainer = SegmentationTrainer(
        model, optimizer, seg_criterion, aux_criterion,
        train_loader, val_loader, scheduler, device, cfg
    )

    trainer.train()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Single-pixel (Hadamard) semantic segmentation training")
    parser.add_argument('--config', type=str, required=True, help="path to the config file")
    parser.add_argument('--dataset', type=str, default=None, help="override the dataset name")
    parser.add_argument('--epochs', type=int, default=None, help="override the number of epochs")
    parser.add_argument('--batch_size', type=int, default=None, help="override the batch size")
    parser.add_argument('--seed', type=int, default=42, help="random seed (keeps the checkpoint directories apart when running several seeds)")
    parser.add_argument('--max_steps_per_epoch', type=int, default=None,
                        help="limit optimizer steps per epoch (used by the paper's instrumented protocol)")
    parser.add_argument('--refuse_existing_output', action='store_true',
                        help="fail if this run's checkpoint or TensorBoard directory already exists")
    parser.add_argument('--gradient_diagnostics_jsonl', type=str, default=None,
                        help="write per-step unweighted gradient geometry and weighted TPLS pull to JSONL")
    parser.add_argument('--gradient_stepwise_schedule', action='store_true',
                        help="compress adaptive phase ratios over optimizer steps (released gradient protocol)")
    parser.add_argument('--run_label', type=str, default=None,
                        help="safe label appended to the experiment directory and diagnostic records")

    args = parser.parse_args()
    main(args)
