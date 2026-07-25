# Reproducing the EpiInsula results

**If you only want the figures, you do not need any of this.** The figure-input tables are in the
package; `bash rebuild_figures.sh` re-renders all twelve items (verified pixel-identical to the
published figures). What follows is the chain that regenerates those tables from the public data.

End-to-end chain, in execution order. Every command is run from the package root with

```bash
cd EpiInsula_code_20260724
export EPIINSULA_ROOT="$PWD"
export PYTHONPATH="$PWD"
```

Rough cost, measured on the reference machine:

| | |
|---|---|
| download | ~22 GB (bigWigs + hg38); + ~23 GB if the Hi-C/Micro-C matrices for the browser panels are needed |
| intermediate HDF5 | ~19 GB for the four ±250 kb stores, then **~71 GB** for the four ±1 Mb `win1m` stores (17.6–19.2 GB each) |
| training caches | the float16 channel-subset caches under `data/processed/` grew to ~116 GB across all campaigns |
| **free disk** | **plan for ≥ 150 GB**, more if you run every ablation arm |
| GPU | ~6 GPU-hours for the 60 main-model runs, ~30 GPU-hours for the full comparison campaign (RTX 5090) |

---

## 1. Data

```bash
bash scripts/download_data.sh                 # ENCODE + 4DN bigWigs + hg38 into data/raw/
bash scripts/download_data.sh --check         # verify only
export HG38_FA="$PWD/data/raw/reference/hg38.fa"
python3 scripts/00_sanity_check.py            # channels, chromosome naming, index files
```

Accessions: `DATA_DOWNLOAD.md`. TLS verification is on; set `INSECURE_TLS=1` only if your
site's HTTPS proxy makes certificates unverifiable.

## 2. Build the model substrate

```bash
for cell in h1hesc gm12878 imr90 k562; do
    python3 scripts/10_build_processed.py \
        --config configs/base.yaml \
        --phase-config configs/v8_singlecell/unified/v8_singlecell_unified_${cell}.yaml
done
python3 scripts/11_verify_processed.py

# widen to the ±1 Mb store the current window (±700 kb) is cropped from
python3 scripts/deepis_direct/rebuild_window_variant.py --half-window-kb 1000 --variant win1m
python3 scripts/deepis_direct/verify_clean_data.py
```

Produces `data/processed/joint_v8_<cell>_win1m.h5` (one per cell line).

## 3. Five-fold outer cross-validation (60 runs)

```bash
python3 scripts/deepis_direct/make_clean_outer_manifest.py    # 4 cells x 5 folds x 3 seeds
python3 scripts/deepis_direct/prepare_clean_outer_scalers.py  # train-only scalers, per fold+cell
python3 scripts/deepis_direct/write_clean_freeze_manifest.py  # freezes inputs + split
python3 scripts/deepis_direct/run_clean_outer_queue.py --dry-run
python3 scripts/deepis_direct/run_clean_outer_queue.py        # executes the queue, resumable
python3 scripts/deepis_direct/monitor_clean_outer_queue.py    # progress (optional)
```

Every job is one invocation of the trainer, e.g.

```bash
python3 -m src.deepis_direct.train --cells h1hesc --seed 42 --variant win1m \
    --coarse-half-kb 700 --lr 3e-4 --dropout 0.3 --weight-decay 1e-3 --width 128 \
    --patience 12 --input-scaling train_robust --input-source h5_float32 \
    --val-chroms 13 --test-chroms 0 10 14 19 20 --tag CLEAN_OOF_F0_h1hesc
```

Chromosome indices are 0-based autosome indices (i → chr(i+1)); the exact per-fold
validation/test sets are written into `results/deepis_direct/clean_outer_cv/job_manifest.tsv`
by step 3.1. Verify and analyse:

```bash
python3 scripts/deepis_direct/verify_clean_outer_artifacts.py   # freeze-drift gates report
                                                                # as skipped on a fresh run
python3 scripts/deepis_direct/verify_run_reproduction.py
python3 scripts/deepis_direct/verify_train_scaling.py
python3 scripts/deepis_direct/analyze_clean_outer_oof.py   # -> clean_oof_analysis.json,
                                                           #    clean_oof_seedwise.csv
```

## 4. Comparison methods (all at 3 seeds, identical folds and inputs)

```bash
# published-method re-implementations + neural baselines (CT-TADB, preciseTAD, pTADS,
# MLP, SimpleCNN) -- queue over the same 20 fold x cell cells, 3 seeds
python3 scripts/deepis_direct/figures_v3/run_clean_comparison_parallel.py \
    --seeds 42 13 99 --workers 4 --execute

# random-forest arms
python3 scripts/deepis_direct/figures_v3/run_rf_arms.py --seed 42
python3 scripts/deepis_direct/figures_v3/run_rf_arms.py --seed 13
python3 scripts/deepis_direct/figures_v3/run_rf_arms.py --seed 99

# Ridge / XGBoost at the identical window
python3 scripts/deepis_direct/run_classical_ml_3seed.py --seeds 42 13 99 --execute
python3 scripts/deepis_direct/run_classical_ml_3seed.py --aggregate

# baseline manifest + out-of-fold analysis
python3 scripts/deepis_direct/make_clean_baseline_manifest.py
python3 scripts/deepis_direct/write_clean_baseline_freeze.py   # freezes the baseline lane
python3 scripts/deepis_direct/run_clean_baseline_queue.py
python3 scripts/deepis_direct/analyze_clean_baseline_oof.py
```

## 5. Interpretation, transfer and cross-cell analyses

```bash
# leave-one-track-out / dose / dissociation inputs for Fig 4
python3 scripts/deepis_direct/interp_clean_recompute.py --seeds 42 13 99
python3 scripts/deepis_direct/figures_v3/fig4_attribution.py
bash    scripts/deepis_direct/run_final_split.sh             # full-6-track reference runs
python3 scripts/deepis_direct/build_ablation_caches.py       # channel-subset caches (once)
bash    scripts/deepis_direct/run_channel_ablation.sh        # ablated arms; README §7.2 on its split
python3 scripts/deepis_direct/analyze_channel_ablation_deviation.py
python3 scripts/deepis_direct/aggregate_channel_ablation.py
python3 scripts/deepis_direct/export_tidy.py --only-ablation # -> revision/tidy/ablation.csv (SF3)

# cross-cell transfer inputs for Fig 6
python3 scripts/deepis_direct/fig7_transfer_matrix.py
python3 scripts/deepis_direct/fig7_adabn.py
python3 scripts/deepis_direct/fig7_fewshot.py --budgets 0.005 0.01 0.05 0.25 --execute
python3 scripts/deepis_direct/fig7_fewshot_analyze.py
```

## 6. Figure data

```bash
python3 scripts/deepis_direct/fig3_comparison_data.py            # Fig 3 A/B/C tables
python3 scripts/deepis_direct/figures_v3/fig3_significance.py    # paired statistics
python3 scripts/deepis_direct/fig4_reduce_panels.py              # Fig 4 A/C/D tables
python3 scripts/deepis_direct/fig6_prep_transfer_csv.py          # Fig 6 A/B/C + ceiling
python3 scripts/deepis_direct/supp_g4_decomposition.py           # SF1 table
python3 scripts/deepis_direct/figures_v3_R/fig2_prep.py          # Fig 2 + SF2 tables
```

`fig4_reduce_panels.py`, `fig6_prep_transfer_csv.py` and `supp_g4_decomposition.py` are pure
reductions: they re-derive the plotted tables from the stored per-run outputs and each was
verified to reproduce the committed tables byte-for-byte (except the Fig 6 few-shot panel —
README §7.1).

## 7. Figures

The fastest path is `bash rebuild_figures.sh` (uses the shipped tables). The commands below rebuild
each figure individually and are what that script runs.

```bash
R="${RSCRIPT:-Rscript}"
bash scripts/deepis_direct/figures_v3_R/build_fig1.sh            # Fig 1 (needs Arial + gs)
$R   scripts/deepis_direct/figures_v3_R/fig2_prediction.R        # Fig 2
$R   scripts/deepis_direct/figures_v3_R/fig3_comparison.R        # Fig 3
$R   scripts/deepis_direct/figures_v3_R/fig4_interp_clean.R      # Fig 4
$R   scripts/deepis_direct/figures_v3_R/fig6_transfer.R          # Fig 6
$R   scripts/deepis_direct/figures_v3_R/supp_g4.R                # SF1
$R   scripts/deepis_direct/figures_v3_R/supp_perchrom.R          # SF2
$R   scripts/deepis_direct/figures_v3_R/supp_ablation.R          # SF3
$R   scripts/deepis_direct/figures_v3_R/ST1_model_architecture.R # ST1
$R   scripts/deepis_direct/figures_v3_R/ST2_provenance.R         # ST2
```

Browser-based figures need the pyGenomeTracks environment (`PGT_PYTHON`) and the `.mcool`
contact matrices:

```bash
python3 scripts/deepis_direct/fig5_panelA_browser.py     # Fig 5A  (chr10 multi-domain)
python3 scripts/deepis_direct/fig5_panelB_browser.py     # Fig 5B  (BCL6 + Micro-C)
$R   scripts/deepis_direct/figures_v3_R/fig5_biology.R   # composes Fig 5
python3 scripts/deepis_direct/fig7_col3a1_browser.py     # Fig 7A
python3 scripts/deepis_direct/fig7_quantify.py           # Fig 7 D/E quantification
python3 scripts/deepis_direct/fig7_compose.py            # composes Fig 7
```

Figure 7 was published with matplotlib 3.8.4; other versions shift text by a few pixels (numbers
unchanged). Panels 7B/7C read `figure_data/fig7_panelBC_cache.json` when the raw bigWig/`.mcool`
files are absent and recompute from them when present — identical values either way.

Outputs go to `figures/main_v3_R/` (`FigN.pdf` + `FigN.png` at 600 dpi; Fig 7 PNG is 300 dpi
because it is assembled in matplotlib).

## 8. Tests

```bash
python -m pytest tests -q          # expect: 42 passed, 10 skipped
```

Covers the model, the data pipeline and target/input scalers, gap-aware genomic resampling,
the deep baselines, and the out-of-fold analysis plumbing. The ten skips are the tests that
need the built HDF5 or the run directories.
