#!/usr/bin/env bash
# Train and test every noise-free experiment at 3.13% sampling; scores go to results/clean/.
#   bash scripts/run_all.sh               one seed
#   MODE=full bash scripts/run_all.sh     the paper's three seeds
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=$PWD
py=${PYTHON_BIN:-python}
[ "${MODE:-smoke}" = full ] && SEEDS="42 43 44"

for seed in ${SEEDS:-42}; do
  for run in rev_{carvana,mnist,wbc}_{traditional,fcn,no_aux,fixed,tpls} lift_wbc_{gru,srconv,attn,inr,mamba,kan}; do
    $py -m scripts.train --config $run --seed $seed
    $py -m scripts.evaluate --ckpt_path checkpoints/${run}_s$seed/best.pth --split test --out_json results/clean/${run}_s$seed.json
  done
  # reconstruct first, then the segmenter trained on clean images
  for data in carvana mnist wbc; do
    for method in tradgi admm-l1; do
      $py -m scripts.reconstruct_eval --config rev_${data}_traditional --ckpt_path checkpoints/rev_${data}_traditional_s$seed/best.pth \
        --method $method --sampling_rate 0.03125 --split test --out_json results/clean/recon_${data}_${method}_s$seed.json
    done
  done
done
