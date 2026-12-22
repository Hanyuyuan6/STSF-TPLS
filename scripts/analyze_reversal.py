# -*- coding: utf-8 -*-
"""Multi-seed reversal analysis (stdlib only, no torch).

For each (dataset, SNR): mean/std/min of the image-free STSF model over the seeds, mean/std/max of the
strongest clean-trained task-adapted (TA) arm, the mean margin and the worst-case seed pairing
(STSF min - TA max). Noise-augmented TA arms (naug) are not counted as the strongest TA.

Input: the results CSV written by scripts/merge_results.py (families noise_ac / ta_noise).
Run (repo root):  python scripts/analyze_reversal.py [path/to/master_results.csv]
                  (default: <repo>/results/master_results.csv)
"""
import json, csv, re, glob, os, sys, statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OVN = os.path.join(ROOT, 'overnight_results')
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'results', 'master_results.csv')
rows = []  # each: dict(dataset, arm, seed, snr, ns, fg)

def add(dataset, arm, seed, snr, ns, fg_pct):
    # fg_pct is in percent (0-100): the CSV already is, JSON fractions are multiplied by 100 first.
    if fg_pct is None or dataset is None or arm is None or fg_pct == '': return
    rows.append(dict(dataset=dataset, arm=arm, seed=int(seed), snr=int(float(snr)),
                     ns=(int(ns) if ns is not None else 0), fg=float(fg_pct)))

# Eval JSONs are off by default, since they would count s43/s44 twice on top of the merged CSV.
# USE_JSON=1 also scans OVN, an optional local directory of eval JSONs.
for f in (glob.glob(os.path.join(OVN, '**', '*.json'), recursive=True) if os.environ.get('USE_JSON') else []):
    d = json.load(open(f))
    m = d.get('metrics', {}); fg = m.get('miou_fg')
    fg = fg * 100.0 if fg is not None else None  # fraction to percent
    name = d.get('experiment') or d.get('experiment_name') or os.path.basename(f)
    snr = d.get('noise_snr_db'); ns = d.get('noise_seed')
    # image-free: rev_{ds}_{tpls|fcn}_m512_s{seed}
    mo = re.match(
        r'^rev_([A-Za-z0-9][A-Za-z0-9-]*)_(tpls|fcn)_m512_s(\d+)(?:_|$)',
        name,
    )
    if mo:
        ds, mdl, seed = mo.group(1), mo.group(2), mo.group(3)
        add(ds, 'stsf' if mdl == 'tpls' else 'spifs', seed, snr, ns, fg); continue
    # TA seed: ta_{ds}_{hsi|cs}_s{seed}
    mo = re.match(
        r'^ta_([A-Za-z0-9][A-Za-z0-9-]*)_(hsi|cs)_s(\d+)(?:_|$)',
        name,
    )
    if mo:
        ds, meth, seed = mo.group(1), mo.group(2), mo.group(3)
        add(ds, f'ta_{meth}', seed, snr, ns, fg); continue
    # TA naug: ta_{ds}_hsi_{naug20|naugmix}
    mo = re.match(
        r'^ta_([A-Za-z0-9][A-Za-z0-9-]*)_hsi_(naug20|naugmix)(?:_|$)',
        name,
    )
    if mo:
        ds, tag = mo.group(1), mo.group(2)
        add(ds, f'ta_{tag}', 42, snr, ns, fg); continue

# master_results.csv: AC-referenced noise families only ('noise_eval' is full-referenced,
# 'train_noisy' is deprecated).
if os.path.exists(CSV):
    for r in csv.DictReader(open(CSV)):
        fam = r.get('family', '').strip()
        if fam not in ('noise_ac', 'ta_noise'):
            continue
        exp = r['experiment']; snr = r.get('eval_noise_db', '').strip(); fg = r.get('miou_fg', '').strip()
        if not fg or not snr: continue
        seed = r.get('seed', '42').strip() or '42'
        mo = re.search(r'_ns(\d+)', exp); ns = mo.group(1) if mo else None
        if fam == 'noise_ac':
            # `_m512` is optional: run_all.sh and the README train the same 3.13% models under
            # the plain `rev_<ds>_<model>` name, other runs use `rev_<ds>_<model>_m512_*`.
            m2 = re.match(
                r'^rev_([A-Za-z0-9][A-Za-z0-9-]*)_(tpls|fcn)(?:_m512)?(?:_|$)',
                exp,
            )
            if m2: add(m2.group(1), 'stsf' if m2.group(2) == 'tpls' else 'spifs', seed, snr, ns, fg)
        else:
            m3 = re.match(
                r'^ta_([A-Za-z0-9][A-Za-z0-9-]*)_(hsi|cs)(?:_|$)',
                exp,
            )
            if m3: add(m3.group(1), f'ta_{m3.group(2)}', seed, snr, ns, fg)

# no input: the repository ships neither the eval JSONs nor the CSV
if not rows:
    sys.stderr.write(
        "ERROR: no reversal records loaded — nothing to aggregate.\n"
        f"  CSV looked for: {CSV} (exists={os.path.exists(CSV)})\n"
        f"  optional USE_JSON drop-box: {OVN} (exists={os.path.isdir(OVN)})\n"
        f"  per-run eval JSONs are written under checkpoints/<run>/eval/ by evaluate.py\n"
        "  Metric tables are not distributed with the repo — build one from your own runs:\n"
        "      python scripts/merge_results.py\n"
        "  (aggregates checkpoints/<run>/eval/*.json and results/**/*.json into\n"
        "   results/master_results_merged.csv), then point this script at it:\n"
        "      python scripts/analyze_reversal.py results/master_results_merged.csv\n")
    sys.exit(1)

# reversal table
def sel(ds, arm, snr):
    return [r['fg'] for r in rows if r['dataset'] == ds and r['arm'] == arm and r['snr'] == snr]

datasets = sorted(set(r['dataset'] for r in rows))
print(f"loaded {len(rows)} records | datasets={datasets}")
print(f"arms present: {sorted(set(r['arm'] for r in rows))}\n")
for ds in datasets:
    print(f"===== {ds.upper()} =====")
    print(f"{'SNR':>4} | {'STSF n/mean/std/min':>26} | {'strongest-TA n/mean/std/max':>30} | {'margin':>7} | {'worst':>7}")
    for snr in [40, 30, 20, 15, 10]:
        s = sel(ds, 'stsf', snr)
        if not s: continue
        s_seeds = sorted(set(r['seed'] for r in rows if r['dataset']==ds and r['arm']=='stsf' and r['snr']==snr))
        # strongest clean-trained TA arm (hsi/cs) at this SNR; noise-augmented arms are excluded
        ta_arms = [a for a in set(r['arm'] for r in rows if r['dataset']==ds and r['snr']==snr)
                   if a.startswith('ta_') and 'naug' not in a]
        best = None
        for a in ta_arms:
            v = sel(ds, a, snr)
            if v and (best is None or st.mean(v) > st.mean(best[1])):
                best = (a, v)
        smean, sstd, smin = st.mean(s), (st.pstdev(s) if len(s)>1 else 0), min(s)
        if best:
            a, tv = best; tmean, tstd, tmax = st.mean(tv), (st.pstdev(tv) if len(tv)>1 else 0), max(tv)
            margin, worst = smean - tmean, smin - tmax
            # 4 decimals, so that the 1-decimal table values are rounded only once
            print(f"{snr:>4} | seeds{s_seeds} {smean:8.4f}/{sstd:4.2f}/{smin:6.2f} | {a:>10} {tmean:8.4f}/{tstd:4.2f}/{tmax:6.2f} | {margin:+8.4f} | {worst:+6.2f}")
        else:
            print(f"{snr:>4} | seeds{s_seeds} {smean:8.4f}/{sstd:4.2f}/{smin:6.2f} | (no TA yet)")
    print()
