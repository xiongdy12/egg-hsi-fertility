# Spatial–spectral deep learning for pre-incubation egg fertility screening

Code and results for the manuscript

> T. A. Prasetyo, *Spatial context in YOLO11-based hyperspectral imaging for pre-incubation egg fertility
> detection: a leakage-controlled evaluation with matched non-spatial controls*, submitted to
> *Signal, Image and Video Processing* (first revision: version 2.0.0 of this repository).

All experiments use the public transmission hyperspectral egg dataset of Ahmed et al.
(Illinois Data Bank, <https://doi.org/10.13012/B2IDB-8141497_V1>, CC0; data descriptor:
*Scientific Data* 13:237, 2026, <https://doi.org/10.1038/s41597-026-06556-1>).
The hyperspectral cubes are not redistributed here; download them from the Illinois Data Bank.

## Reproduce the tables and figures of the revised paper

No GPU and no cubes are needed. The archive holds the predicted score of every egg for every network, fold and
seed, and the published mean spectra.

```bash
pip install -r requirements_tables.txt
tar xzf scores_revision.tgz -C .                                    # runs/, runs_nested/, runs_temporal/, ...
python paper_statistics.py --data . --out results_paper             # about 10 minutes on two CPU cores
python backbone_controls.py --data . --stats results_paper --out results_backbones
python architecture_selection.py --data . --stats results_paper --out results_selection
python paper_figures.py --stats results_paper --data . --egg egg_example.npz --out figures
```

These scripts compute the performance tables, confidence intervals and tests. Eggs of one acquisition date are not
independent, so all intervals and tests resample whole dates. Their output is also stored in `results/results_paper/`,
`results/results_backbones/` and `results/results_selection/`, with the scores behind the main tables in
`scores_lodo.csv`, `scores_forward.csv` and `scores_forward_inner.csv`.

`ANALYSIS_PLAN.md` records how the experiments of the second and third round would be analysed. It was written before
their results were seen; two later additions are marked there as exploratory.

## Run the experiments

| Step | Script(s) | Output | Section of the paper |
|---|---|---|---|
| 1. Download (parallel, resumable) | `download_data.sh`, `pdownload.py`, `inspect_data.py` | `raw/` | 2.1 |
| 2. Mean-spectrum baselines, nested tuning | `baseline.py` | `results_baseline/` | 2.4, 3.1 |
| 3. Egg traits: classifier, residuals, matching | `confound.py` | `results_confound/` | 3.1, S2 |
| 4. Matching of files and records by spectrum | `audit_ids.py` | `audit_ids.csv` | 2.2, S8 |
| 5. Preprocessing of the cubes | `prepare_cubes.py` | `cubes/` | 2.5, S3 |
| 6. First version: seed 0 of all networks, five seeds of YOLO11s and C1 at k = 16 | `train_cube.py`, `run_cube.sh`, `run_nca.sh`, `run_revisi.sh` | `runs/` | 2.5, 3.2 |
| 7. Revision (8980 trainings): stronger controls, all networks with five seeds, projection width and architecture selected on inner folds, spatial tests, forward split, rolling retraining, training without marked eggs | `run_revision.sh`, `train_cube.py`, `spatial_tests.py`, `configs_rev1/`, `configs_rev2/`, `configs_rev3/` | `runs*/`, `results_spatial_rev1/` | 3.2–3.7 |
| 8. Shell marks | `ink_check.py`, `contact_sheets.py` | `results_ink/` | 2.2, S8 |
| 9. Grad-CAM | `gradcam_spatial.py` | `figures/` | S4 |
| 10. Latency | `benchmark_latency.py` | `results_latency*/` | S9 |

Every step that depends on data (preprocessing, band selection, tuning, BatchNorm statistics, fusion weights,
thresholds) uses the training dates of a fold only. Usage examples are given in the header of each script.

Names of the networks in `runs*/`: `yolo11s_all16` (YOLO11s, k = 16), `specpool_all16` (control C1, mean pooling),
`deepsets_all16` (C2, Deep Sets), `deepsetsR_all16` (C2-L, large Deep Sets), `*_permtrain` (trained and tested on permuted
pixels; `yolo11s_all16_permtrain` is C3), `pls_anchor_*` (anchored on PLS-DA). `_s1` to `_s4` mark further seeds,
`fold_<date>.json` the held-out date, `fold_<date>__in<j>.json` an inner fold.

`supplementary/` contains Online Resource 2 (45 files whose name differs from the record that their spectrum matches)
and Online Resource 3 (57 eggs with marks, cracks or a truncated image).

## Changes in version 2.0.0

- Confidence intervals and tests resample acquisition dates. The scripts `final_analysis.py`, `nca_analysis.py`,
  `tf_analysis.py`, `recalib.py`, `aggregate_cube.py`, `sensitivity.py` and `make_figures.py` belong to the first version
  of the manuscript, resample eggs and are kept for reference only.
- In the forward split, PLS-DA outputs are converted to probabilities by Platt scaling instead of clipping.
  Clipping fixed 28 % of the test eggs on the fertile side and understated PLS-DA after recalibration.
- Sorting thresholds are taken from inner validation on the training dates.
- New controls (Deep Sets in two sizes, networks on permuted pixels), spatial tests with retraining, projection width,
  fusion weight and architecture selected on inner folds, rolling retraining, five seeds for all networks.
- The configuration `yolo11s_vip5` uses the five bands with the highest Fisher scores, not VIP bands.

## Environment

Networks: Ubuntu (NVIDIA DGX, B200 GPUs) with Python 3.12; package versions are listed in `requirements.txt` (PyTorch for
CUDA 12.8: add `--extra-index-url https://download.pytorch.org/whl/cu128`). Tables and figures: `requirements_tables.txt`, no GPU.
Processed cubes need about 48 GB of disk (12 GB at 128 × 128 pixels).

## Citation and licence

Please cite the paper, this archive (see `CITATION.cff`) and the dataset of Ahmed et al.
Code: MIT licence (see `LICENSE`). Dataset, including the mean spectra in `scores_revision.tgz`: CC0, by the original authors.
