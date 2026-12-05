# Phase 26 — retrospective descriptive audit (Round 2 R6.2, R6.5, R6.6)

No new generator/forecaster fits. No new H4 rule, threshold, causal claim or p-values.

## Inputs and execution

Place the separately delivered `ASOC_Phase26_Historical_Inputs.zip` in the repository root. It contains byte-identical CSV members selected from the V5.3 journal candidate and V4.3 private evidence archive, with member paths and SHA256 manifest. Do not commit this private input bundle. The full audit also requires local `data/real/{weather,electricity}.npy` and the complete Phase 21 `results/asoc_revision/phase21_replication/{records,origins,pools}`. Use the original `sli_2` environment. No changes to packages or historical files.

```powershell
python -m unittest discover -s tests -p 'test_asoc_phase26_descriptors.py' -v
python -m scripts.asoc_phase26_descriptors
```

`--historical-only` is an optional separate output, not a substitute for the exact-pool diagnostic. Existing output is never overwritten. Use `--output` for a different output directory if needed. No GPU is required.

## Fixed scope

- Omega: compare the previously selected 2/4/2 Fourier configurations and restrict all three levels to common backbone seeds 0 and 1; summarize existing series-level paired MSE percentages. Within-seed contrasts are descriptive, not independent randomized interventions. No interpolation or monotonicity claim; omega levels are design points.
- H4: recompute archived policy confusion matrices, including matched DLinear cells where no positive class exists (undefined recall/balanced accuracy/MCC are left missing). Original fixed-epoch evidence is historical only; the real-domain LODO summary is copied with explicit provenance, not newly recalculated. No replacement selector.
- Phase 13: descriptive correlations on reconstructed pool diagnostics (six distinct non-Fourier series, paired regimes). Do not treat the 12 rows as 12 independent series or the reconstructed pools as original.
- Phase 21: verify 280 replication origin files and all 10 persisted VAE pool hashes, pinned configuration and prepared NPY hashes. Use only training-window target values at the original scarce split. Reuse Phase 13 diagnostics with fixed 512 maximum windows, 32 projections, seed 13071, ACF lags 1/2/6/12/24. Real-real windows can overlap; shuffled reference is diagnostic. Pair model seeds against each matched real control and collapse within each pool. Correlate four prespecified distance metrics with median paired MSE differences separately by domain/checkpoint/control, five pools per analysis. Do not pool domains, infer causality, conduct multiple-testing inference or interpret these as a deployable decision rule. All outcomes remain visible even if unfavorable. Weather %10 target-only is free of known sentinel/cadence issues; contaminated Weather %25/%100 are outside scope.

Output `results/asoc_revision/phase26_descriptors/` includes audit manifest, source/output SHA256, omega tables, historical H4/fidelity, exact-pool distances/effects/correlations. Archive the complete folder privately. The original archived H4 and Fourier evidence does not gain new independent samples through re-analysis.
