# Source data

The tables each figure script reads. Every file is the exact output of the
pipeline step named beside it, so the figures rebuild without re-running any
training. File names are kept as the pipeline writes them.

| File | Used by | Produced by |
|---|---|---|
| `panelA.csv`, `panelB.csv`, `panelC_all.csv`, `panelC_all_stats.json` | Fig 2, Fig S2 | `figures/fig2_prepare_data.py` |
| `panelA_pearson.csv`, `panelB_boundary.csv`, `panelC_delta.csv`, `fig3_comparison_data.json` | Fig 3 | `figures/fig3_prepare_data.py` |
| `interp_distance_clean.csv`, `dose_clean_ci.csv`, `dissociation_clean.csv`, `interp_nonlin_clean.csv` | Fig 4 A, C, D, E | `figures/fig4_prepare_data.py` |
| `channel_ablation_deviation.csv` | Fig 4 B | `pipeline/export_tables.py --only-ablation` |
| `panelA_matrix.csv`, `ceiling.csv`, `panelB_adabn.csv`, `panelC_fewshot.csv` | Fig 6 | `figures/fig6_prepare_data.py` |
| `fig7_col3a1_methodpreds.json`, `fig7_recovery.json`, `fig7_panelBC_cache.json` | Fig 7 | `pipeline/quantify_cell_specificity.py`, packaged cache |
| `g4_decomposition.csv` | Fig S1 | `figures/figS1_prepare_data.py` |
| `ablation.csv` | Fig S3 | `pipeline/export_tables.py --only-ablation` |
| `fig4_data.json`, `interp_perlocus_*.npz` | upstream of Fig 4 | `pipeline/compute_distance_profile.py`, `pipeline/compute_attribution.py` |
| `clean_oof_*.csv/.json`, `job_manifest.tsv` | cross-validation summary | `pipeline/analyze_oof.py` |
| `transfer_matrix*.json`, `is_similarity.json` | upstream of Fig 6 | `pipeline/compute_transfer_matrix.py`, `pipeline/compute_adabn.py` |
| `fewshot_per_run.csv` | few-shot provenance | recovered from the archived run summaries |
| `data_manifest.json`, `data_md5_verification.json` | Table S2 provenance | frozen input manifest |
| `genes_protein_coding.bed` | locus screens | GENCODE protein-coding genes |

`panelC_all.csv` is the largest file (24.7 MB): the 1,028,331 predicted-versus-
measured pairs behind Fig 2C.
