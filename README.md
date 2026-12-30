# STSF-TPLS

[![arXiv](https://img.shields.io/badge/arXiv-2607.22077-b31b1b.svg)](https://arxiv.org/abs/2607.22077)
[![License](https://img.shields.io/github/license/Hanyuyuan6/STSF-TPLS)](LICENSE)
[![CI](https://github.com/Hanyuyuan6/STSF-TPLS/actions/workflows/tests.yml/badge.svg)](https://github.com/Hanyuyuan6/STSF-TPLS/actions)

Segments a scene straight from single-pixel measurements, without reconstructing an image first. A bidirectional GRU reads the
measurement sequence, a content-adaptive cross-attention lift maps it onto a 2D feature grid, and a U-Net++ decoder draws the
mask: spatiotemporal soft fusion (STSF). During training an auxiliary branch learns to reconstruct the image under a
task-prioritized loss schedule (TPLS); the mask never uses its output.

Code for **"The Lift Spectrum: How Measurement-to-Space Mapping Shapes Noise Robustness in Single-Pixel Sensing"**
([arXiv:2607.22077](https://arxiv.org/abs/2607.22077)). The code as it stood for version 3 of the preprint is the tag `arxiv-v3`.

First author: [Yuyuan Han](https://hanyuyuan6.github.io/)

## Quick start

```bash
conda create -n sps python=3.11 && conda activate sps
pip install -r requirements.txt
python -m pytest tests/ -q
python -m scripts.train --config rev_mnist_tpls --seed 42 --epochs 1        # MNIST downloads itself; no GPU needed
python -m scripts.evaluate --ckpt_path checkpoints/rev_mnist_tpls_s42/best.pth --split test
```

One epoch only shows that everything runs. Run all commands from the repository root. `evaluate` prints PA, mPA, mIoU and mDice, and the
foreground scores `miou_fg` and `mdice_fg` that the paper reports. Trained weights are not distributed.

## Which command gives which figure or table

Numbers are those of the preprint, version 3; S marks its supplement. `<run>` is a run name, and `<data>` is `carvana`, `mnist` or `wbc`.
Each row is trained with `python -m scripts.train --config <run> --seed 42` (then 43 and 44) and scored with `evaluate`, unless it says otherwise.

| In the paper | Runs | Commands |
|---|---|---|
| Fig. 2(a)–(c), accuracy against noise | `rev_<data>_{tpls,fcn}`, `ta_<data>_{hsi,cs}` | [Noise](#noise) |
| Fig. 2(d)–(f), Fig. S7, Table S7, sampling ratio | the same with `_m64` … `_m2048` | `train`, `evaluate` |
| Fig. 3, Fig. S3, Fig. S6, example masks | as Fig. 2(a)–(c), and `rev_<data>_traditional` | `evaluate … --save_vis_dir masks/<run>` |
| Table I, lift modules | `lift_wbc_{attn,gru,srconv,inr,mamba,kan}` | `run_all.sh` |
| Fig. 5, Fig. S2, Fig. S5, auxiliary loss | `rev_carvana_{fcn,no_aux,fixed,tpls}`; Fig. S5 `rev_<data>_{fcn,tpls}` | `run_all.sh`; curves: `tensorboard --logdir runs` |
| Figs. 6 and 7, optical bench | `rev_mnist_{tpls,fcn}_m512`, `ta_mnist_hsi` | [Your own measurements](#your-own-measurements) |
| Noise gain of the reconstruction, Section V-C | none | `python -m scripts.noise_amplification --dataset mnist --snr_db 20 --output gain.json` |
| Table S3, sequence encoders | none | [Comparison-of-SPI-DLs](https://github.com/Hanyuyuan6/Comparison-of-SPI-DLs) |
| Table S4, gradients | `rev_mnist_tpls` | `python -m scripts.run_gradient_protocol --output_dir results/gradients` |
| Table S5, segmenter trained on noisy images | `ta_mnist_hsi_{naug20,naugmix}` | [Noise](#noise) |
| Section S5, reconstruction with the off-the-shelf segmenter | `rev_<data>_traditional` | `run_all.sh` |

`bash scripts/run_all.sh` trains and scores all noise-free runs at 3.13% with one seed, and `MODE=full bash scripts/run_all.sh` with the
paper's three. To draw the reconstruct-first masks at 20 dB of Figs. 3 and S6, use
`scripts/ta_infer_20db.py` in the tag `arxiv-v3`. The gradients of Table S4 were measured with the stages ending after whole epochs (80/120/160 steps); the
script uses 108/108/144, so it does not reproduce them exactly.

## Runs

A run name is put together from the parts in [`configs/experiments.yaml`](configs/experiments.yaml), on top of `configs/base_config.yaml`:

| Name | Network |
|---|---|
| `rev_<data>_tpls`, `_no_aux`, `_fixed` | STSF with the TPLS schedule, without the auxiliary loss, with a fixed weight |
| `rev_<data>_fcn` | SPIFS, the static projection |
| `rev_<data>_traditional` | U-Net++ on images |
| `ta_<data>_{hsi,cs}` | U-Net++ trained on reconstructed images |
| `lift_wbc_<lift>` | STSF with another lift |

Endings: `_m<M>` readings instead of 512, `_tn<dB>` noise in training (relative to the whole sequence; not in the paper), `_perm<seed>` another order of the readings. A path to your own
YAML file works in place of a name. The patterns are the first rows of the natural-order (Sylvester) Hadamard matrix; M = 512 is 3.13% of
128×128. `--seed` is added to the checkpoint folder, as in `checkpoints/rev_mnist_tpls_s42/`.

## Data

MNIST downloads itself. For the other two, put the archives under `data_rev/<data>/raw/` and build the splits:

```bash
# Carvana: train.zip and train_masks.zip from https://www.kaggle.com/c/carvana-image-masking-challenge
python -m scripts.prepare_seg_datasets --dataset carvana --data_root data_rev       # no car is in two splits
# WBC: https://github.com/zxaoyou/segmentation_WBC
python -m scripts.prepare_seg_datasets --dataset wbc --data_root data_rev --wbc_protocol paper-legacy-v1
```

`paper-legacy-v1` gives the paper's 231/58/60 images: some source files share a name, and the last one is kept. `full-v2 --force` keeps all
400 (280/60/60) and is meant for new work. The data keep their own terms, see [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).

## Noise

Noise is added to the measurements at a given SNR relative to their AC part, and the networks are not trained on it.

```bash
# STSF and SPIFS: every SNR and noise seed
for snr in 40 30 20 10; do for ns in 1 2 3; do
  python -m scripts.evaluate --ckpt_path checkpoints/rev_mnist_tpls_s42/best.pth --split test --noise_ref ac \
    --noise_snr_db $snr --noise_seed $ns --out_json results/noise/rev_mnist_tpls_s42_snr${snr}_ns${ns}_test.json
done; done

# reconstruct first: write the images, train on them, then test with noise
for split in train val test; do python -m scripts.recon_dump --dataset mnist --method hsi --split $split; done
python -m scripts.train --config ta_mnist_hsi --seed 42
SEEDS=42 DATASETS=mnist METHODS=hsi python -m scripts.ta_noise_eval

# collect the scores and print, for each SNR, STSF against the best reconstruct-first pipeline
python scripts/merge_results.py && python scripts/analyze_reversal.py results/master_results_merged.csv
```

Each `ta_*` run reads its own folder of images: `--out_root data_recon_m64 --bucket_size 64` for `_m64`, `--out_root data_recon_naug20
--noise_snr_db 20` for `_naug20`, and `--out_root data_recon_naugmix --noise_mixed` for `_naugmix`.

## Your own measurements

```bash
python -m scripts.predict_from_bucket --bucket_path capture.mat --mat_key d_B \
    --ckpt_path checkpoints/rev_carvana_tpls_s42/best.pth --save_path mask.png
```

`d_B` holds the differential readings, one per pattern. `scripts/realtest_eval.py` scores the three pipelines on the bench captures of the
MNIST digit, which are not in this repository. `scripts/bench_latency.py` times the pipelines on a GPU, or one network with `--ckpt`.

Load only weights and `.mat` files you trust. The scripts read weights with `weights_only=True`; `--allow_unsafe_pickle` turns that off.

## Citation

```bibtex
@article{han2026liftspectrum,
  title         = {The Lift Spectrum: How Measurement-to-Space Mapping Shapes
                   Noise Robustness in Single-Pixel Sensing},
  author        = {Han, Yuyuan and Li, Jingwei and Zhang, Xiaoxia and Qiu, Long and Wang, Chong and
                   Hao, Wenxuan and Han, Jiangyu and Yao, Xinyu and He, Yuchen and
                   Chen, Hui and Liu, Jianbin and Zheng, Huaibin},
  journal       = {arXiv preprint arXiv:2607.22077},
  year          = {2026},
  eprint        = {2607.22077},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV}
}
```

Code: MIT, see [LICENSE](LICENSE).
