# Phase 24A — validation-trajectory audit, centered ETTh1

ROUND2-R2.3 (also relevant to ROUND2-R6.4). Uses only saved Phase 21 records; no training. Requires Phase 23 patch. The archive verifier checks the fixed Phase 21 protocol, all 140 ETTh1 run records, aligned origin losses and pool hashes; validation curves must contain all 70 checkpoints at 5-step intervals, and stored validation minima must match both nested checkpoint grids (earliest tie). No test outcome determines checkpoint or budget decisions.

Report both coarse and fine checkpoint distributions by arm (20 step-only, 20 duplicated-real, 100 VAE fits); median and interquartile validation trajectories on the common fine grid, all individual trajectories, and representative seed 0 / pool 0 runs fixed by index rather than performance. Late checkpoint is defined descriptively as step >= 280 (80% of budget); report final-checkpoint count and final minus minimum validation loss. Compare within-fit median loss in steps 285–350 with steps 215–280. The two equal-length windows are descriptive diagnostics, not a statistical test. Fits reuse seeds and pools, so do not interpret counts or quartiles as independent statistical observations. This is a post-review analysis, not prospective preregistration. Interior minima support the adequacy of the evaluated allocation but cannot establish convergence, exclude later improvements or prove robustness to longer budgets. Any Phase 24B experiment must use a separately frozen matched-budget design and retain negative outcomes.

PowerShell, repo root, `sli_2`:

```powershell
python -m unittest discover -s tests -p 'test_asoc_phase24_optimization_adequacy.py' -v
python -m scripts.asoc_phase24_optimization_adequacy
Compress-Archive -Path .\results\asoc_revision\phase24_optimization_adequacy -DestinationPath .\ASOC_Phase24A_Results.zip
```

Outputs: checkpoints.csv (280 rows), checkpoint_summary.csv (6), validation_trajectories.csv (9800), trajectory_quantiles.csv (210), representative_seed0.csv (210), late_window_diagnostics.csv (3), source_index.csv (140), analysis.json. All results written to a new directory; existing output is refused. Do not publish private source data or pools.
