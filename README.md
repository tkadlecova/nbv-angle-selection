# Projection-angle selection from a single scout view

Code for the paper *Projection-Angle Selection from a Single Scout View: One-Shot
Set Ranking for Radiographic Inspection* (M. Tkadlecová, P. Blažek,
J. Batenburg, T. Zikmund, J. Kaiser).

A neural ranker selects three follow-up projection angles from one scout
radiograph by scoring all 6,545 candidate angle sets. Training and the main
evaluation are simulated in 2-D parallel-beam geometry with ASTRA; `validation/`
applies the trained ranker to CT scans of printed test parts.

**Naming.** The method is called the *Visibility Set Ranker (VSR)* in the
paper; in the code it appears as SVR (network class `SetVisibilityRanker`,
training script `core/train_svr.py`). The per-defect, per-angle criterion is the
*visibility V*, stored in the HDF5 files under the key `D`. The trained ensemble
is in `checkpoints/seq_ens{1,2,3}.pt`.

## Layout

| Folder | Contents |
|---|---|
| `core/` | phantom generator and visibility V, dataset generation, the ranker and its training, evaluation and paired statistics |
| `experiments/` | ablations and baselines: oracle ladder, weight sweep, frozen fixed protocol, prior-only ablation, flatness of the objective, latency |
| `observer/` | validation of V against a channelized Hotelling observer |
| `validation/` | experimental validation on CT scans of printed parts (standalone), Figure 6, designs of the printed parts |

Scripts in `experiments/` and `observer/` import from the other
folders through the small `_paths.py` next to them, so every script can be
run directly. Data, checkpoints and outputs are read from and written to the
current working directory.

## Installation

```
pip install -r requirements.txt
```

ASTRA Toolbox is easiest to install with conda (`conda install -c astra-toolbox astra-toolbox`).
All projectors are CPU (`strip`); a GPU only speeds up training.

## Pipeline

Run from the folder that holds (or will hold) the data; `<repo>` is the path to this repository.

**1. Data.** One HDF5 file per regime and split. Test sets use the seed
offsets 950000 (realistic), 960000 (random) and 970000 (structured); the
development set uses 900000.

```
python <repo>/core/generate_vmatrix_dataset.py --dist realistic  --n 2000 --seed-offset <train offset> --out dmx_realistic_train.h5
python <repo>/core/generate_vmatrix_dataset.py --dist realistic  --n 150  --seed-offset 950000 --out dmx_realistic_final.h5
python <repo>/core/generate_vmatrix_dataset.py --dist random     --n 150  --seed-offset 960000 --out dmx_random_final.h5
python <repo>/core/generate_vmatrix_dataset.py --dist structured --n 150  --seed-offset 970000 --out dmx_structured_final.h5
python <repo>/core/generate_vmatrix_dataset.py --verify      # closed-form score == angle-by-angle score
```

**2. Training.** Three independently trained models form the ensemble.

```
python <repo>/core/train_svr.py --train dmx_realistic_train.h5 dmx_random_train.h5 dmx_structured_train.h5 \
    --val dmx_dev.h5 --noise          # -> svr_best.pt, rename to svr_ens{1,2,3}.pt
python <repo>/core/train_pointwise.py  --train ... --val dmx_dev.h5 --out pointwise_ens1.pt
```

**3. Evaluation and ablations** — see the tables below. Each script
prints its usage in its header.

## Where each result comes from

| Result | Script |
|---|---|
| Efficiency vs the exhaustive optimum, one-shot / sequential / fixed / random (Table 1) | `core/eval_ranker.py` |
| Paired differences, bootstrap CIs, Wilcoxon tests; angle-wise ablation; one-shot vs sequential; per-object vectors | `core/paired_stats.py` (uses `core/train_pointwise.py`) |
| Noise robustness of the ranker inputs | `core/eval_ranker.py --noise --i0 ...` |
| Oracle ladder: exhaustive, greedy, pointwise | `experiments/greedy_oracle.py` |
| Weight sweep of the min/mean weighting, submodularity violations | `experiments/weight_sweep.py` |
| Fixed protocol frozen on the development set, ranking stability | `experiments/frozen_fixed.py` |
| Prior-only ablation (scout angle without the image) | `experiments/prior_only.py` |
| Inference latency, one-shot vs sequential | `experiments/measure_latency.py` |
| Flatness of the objective near its optimum | `experiments/smoothness_figure.py` |

### Model-observer validation (`observer/`)

| Step | Script |
|---|---|
| Paired projections (defect present / filled with polymer) | `make_cho_dataset.py` |
| CHO, physical rescaling, choice of I0 (`--pilot`) | `cho_validation.py` |
| d' with common random numbers, flatness under the observer | `cho_compare.py` |
| Exhaustive selection, SVR and fixed protocols under the observer, one I0 per run | `pu_oracle_test.py` |
| Split-half headroom above the fixed protocol | `cho_headroom.py` |
| Headroom for budgets of 1, 2 and 3 angles | `cho_budget_sweep.py` |
| Correlation of each factor of V with d' | `v_factor_analysis.py` |
| Binary vs graded metal penalty | `metal_penalty_diagnostic.py` |
| Per-defect vs pooled correlation of V and d' | `per_defect_rho.py` |

```
python <repo>/observer/make_cho_dataset.py --dist realistic --n 50 --seed-offset 950000 \
    --out cho_realistic.h5 --verify-against dmx_realistic_final.h5
python <repo>/observer/pu_oracle_test.py --dist realistic --seed-offset 950000 --cho cho_realistic.h5 \
    --i0 5000 --svr svr_ens1.pt svr_ens2.pt svr_ens3.pt
```

The observer scripts regenerate each phantom from its seed and stop with an
error if the regenerated V matrix does not match the stored one.

### Experimental validation on printed parts (`validation/`)

Both scripts are standalone: the network, the visibility index and the coarse
FBP are copied unchanged from `core/`, so they need no `_paths.py` and run from
any folder. `tifffile` in `requirements.txt` is needed only for TIFF projections.

| Step | Script |
|---|---|
| Reference geometry, V on measured projections, VSR on raw fan-beam scouts, efficiency for all 36 scouts (Table 6) | `real_data_validation.py` |
| Figure 6 (printed design and measured FBP for all parts) | `fig_real_validation.py` |
| Cross-sections of the printed designs, dimensioned drawings, STEP models | `printed_parts/` |

One run per part, on the central detector row of a 360° scan (Zeiss METROTOM
1500, 720 flat-field-corrected projections `correctedXXX.uint16`; the 721st
projection at 360° must be removed):

```
python <repo>/validation/real_data_validation.py --proj proj/val_1 --rows 1024 --row-avg 5 \
    --mag 2 --sdd 1265 --pitch 0.2 --void-round --void-shape region --void-xy <x,y> <x,y> ... \
    --models <repo>/checkpoints/seq_ens1.pt <repo>/checkpoints/seq_ens2.pt <repo>/checkpoints/seq_ens3.pt \
    --out real_val_1_region
python <repo>/validation/fig_real_validation.py --out figs
```

The measured projections are not part of this repository. The void positions
(`--void-xy`) are given manually for each part, and the arguments of every run
are stored in its `summary.json` under `args`. The elliptical part additionally
uses `--body ellipse`, and the earlier cylinder with large holes
`--seed-reach 45 --void-window 121`. The pipeline can be tested end to end
without measured data: `real_data_validation.py --selftest --out real_val_selftest`.

## Data format

`dmx_*.h5`: `sino_all` (n, 36, 512) transmission at all angles, `D` (n, 6, 36)
visibility matrix V padded to 6 defects, `n_def`, `scout_idx`, `L_plastic` and
`L_metal` (separate line integrals, for a later polychromatic model), and
`geom_gt` (64x64 ground-truth maps, not used by the method).

`cho_*.h5` adds `g_full`, `g_ablated` and the per-angle normaliser `denom`.
