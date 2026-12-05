# Phase 23 — centered ETTh1 conditional temporal uncertainty

Reviewer: ROUND2-R2.2. Follow-up analysis of already observed Phase 21 results, not prospective preregistration. No new model fits. Retain all signs and both checkpoint policies.

Fixed archive: Phase 21 config `8e16613654a78ad3fbdf7a00facd40037b4d2c8d0b7ac8ed46e6a0aeeac34d54`, 140 centered ETTh1 fits (20 seeds x 5 VAE pools plus two controls per seed), 3,462 aligned hourly forecast origins, 24-step horizon, 350 optimizer steps. Origin losses are horizon-averaged squared/absolute errors on the original train-standardized target scale. Verify protocol ID, record keys, budgets, dataset and raw fingerprints, pool and origin file hashes, aligned origin indices, and recorded aggregate losses. This is an archive-based analysis, not a retraining audit. Run Phase 21 `--dry-run` separately for its broader integrity checks.

For each origin, average VAE loss across five pools within each model seed; subtract that seed's real-control loss, then average over the 20 seeds. The statistic is the temporal mean of that series. It is **not** Table 10's hierarchical median percentage change. Negative means augmentation helps. Report MSE and MAE, coarse and fine, against both duplicate-real and step-only controls. Controls are shared across pools, not independent fits. Do not resample seed/pool pairs as iid observations.

Use non-circular moving-block bootstrap: sample overlapping blocks with replacement, concatenate and truncate the final block to 3,462 origins. Shared block starts across all eight contrasts. 10,000 draws; seed 2302 plus block length. Primary block 168 hourly origins (one week); sensitivity 24 and 336. Percentile pointwise 95% intervals, not simultaneous intervals. This preserves within-block dependence but not dependence across concatenation boundaries; finite test period, potential nonstationarity and block choice limit interpretation. Conditional on the evaluated models and observed test period, not inference about other model seeds, domains or future periods. Four contiguous nearly equal subperiods are descriptive only; neighboring forecast origins overlap, including at subperiod boundaries. No significance-based selection or deletion of outcomes.

PowerShell, repository root:

```powershell
conda activate sli_2
python -m scripts.asoc_phase21_replication --dry-run
python -m unittest discover -s tests -p 'test_asoc_phase23_temporal_uncertainty.py' -v
python -m scripts.asoc_phase23_temporal_uncertainty
Compress-Archive -Path .\results\asoc_revision\phase23_temporal_uncertainty -DestinationPath .\ASOC_Phase23_Results.zip
```

Outputs: `bootstrap.csv` (24 rows), `subperiods.csv` (32 rows), `paired_origin_means.csv`, `source_index.csv` (140 records), `analysis.json`. Source Phase 21 remains read-only. Existing output directory is refused; use `--output-dir` with a new path for a repeat. Keep private artifacts local pending redistribution review. No raw data or pools are included in this patch.
