import yaml
from pathlib import Path

def load_config(config_path):
    p = Path(config_path)
    with open(p, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    if 'base' in cfg:
        base = load_config(p.parent / cfg['base'])  # relative to this config file
        deep_update(base, cfg)
        cfg = base
    return cfg

def deep_update(base, upd):
    for k, v in upd.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            deep_update(base[k], v)
        else:
            base[k] = v