"""A run name -> its full configuration: base_config.yaml, then the parts of the name in experiments.yaml."""
import re
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[2] / 'configs'
NAME = re.compile(r'(rev|ta|lift)_(carvana|mnist|wbc)_(.+?)(?:_(m\d+|tn\d+|perm\d+|naug20|naugmix))?$')


def load_config(name):
    """`name` is a run name such as rev_carvana_tpls_m64; a path to your own YAML file works too, and may name a `base`."""
    path = Path(name)
    if path.is_file():
        cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
        return deep_update(load_config(path.parent / cfg['base']), cfg) if 'base' in cfg else cfg
    family, dataset, method, ending = NAME.fullmatch(path.stem).groups()
    parts = yaml.safe_load((CONFIGS / 'experiments.yaml').read_text(encoding='utf-8'))
    cfg = yaml.safe_load((CONFIGS / 'base_config.yaml').read_text(encoding='utf-8'))
    deep_update(cfg, parts['datasets'][dataset])
    deep_update(cfg, parts['methods'][{'rev': method, 'ta': 'traditional', 'lift': 'lift'}[family]])
    data, params = cfg['data'], cfg['model']['params']
    if cfg['training']['loss']['adaptive_loss']['enable'] and dataset == 'wbc':
        cfg['training']['loss']['adaptive_loss']['stage1_ratio'] = 0.6
    if family == 'lift':
        params['lift_type'] = method
    if family == 'ta':
        root = f"data_recon{'_' + ending if ending else ''}/{method}_{dataset}"
        data.update(train_dir=f'{root}/train', val_dir=f'{root}/val', require_reconstruction_manifest=True)
        if dataset != 'wbc':
            data['dataset'] = 'custom'
    if ending and ending[0] == 'm':
        data['bucket_size'] = int(ending[1:])
        if family == 'rev':
            params['bucket_size'] = int(ending[1:])
    elif ending and ending.startswith('tn'):
        data['bucket_noise_snr_db'] = int(ending[2:])
    elif ending and ending.startswith('perm'):
        data['perm_seed'] = int(ending[4:])
    cfg['training']['experiment_name'] = path.stem
    return cfg


def deep_update(base, upd):
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base
