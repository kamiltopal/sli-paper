# Phase 26C — corrected Weather, fixed-compute sensitivity

New exploratory experiment, not a rerun of the historical full-history results. Historical contaminated 25% and 100% Weather evidence remains excluded from substantive conclusions, regardless of this outcome. Clean target-only data from Phase 26B, pinned archive SHA, original split timestamps and scarce-start boundaries. No future imputation, no covariates. The historical 10% target-only Phase 21 condition is retained separately; no claim of exact equality of normalization implementations across phases.

Fixed design: 25% and full history, centered iTransformer-lite as in Phase 21; 2 forecaster seeds × (step-only, duplicated-real, VAE pool 0, VAE pool 1) per regime = 16 fits. New VAE pools fitted on each regime's standardized training target only, 30 epochs, latent 16, ratio 1:1. All arms use 1120 Adam steps, lr .001, batch 64, validation every 28 steps (coarse 112), earliest minimum, test only after training. Same fixed budget as the scarce Weather Phase 21 experiment; NOT equal epochs across regimes, and particularly full history may be underoptimized. Interpret within-regime comparisons only, report late checkpoints, both policies, all seeds and pools, regardless of direction. No causal scarcity claim or general optimality. Shared controls and test period, not independent replication. Compare persistence/ridge reference with normalized MSE; scales differ by regime. No retrospective hyperparameter tuning. 

Run in sli_2, with existing Phase 26B directory intact:

```
python -m unittest discover -s tests -p 'test_asoc_phase26c_weather_forecast.py' -v
python -m scripts.asoc_phase26c_weather_forecast --dry-run
python -m scripts.asoc_phase26c_weather_forecast --limit 4
python -m scripts.asoc_phase26c_weather_forecast
```

Resume requires identical protocol, source hashes, software and device. Do not run concurrent processes against this output directory. Report only after all 16 fits. Outputs in `results/asoc_revision/phase26c_weather_forecast`; keep private. Pools and per-origin arrays are persisted. Local unit tests exercise design and curve validation, not CUDA/real training. Git patch adds files only.
