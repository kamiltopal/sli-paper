# Phase 24B — ETTh1 longer-budget sensitivity (Round 2 R2.3 / R6.4)

Fixed post-review follow-up design, not preregistration of the original study. Phase 24A finds that every fine validation checkpoint is selected by step 195, well before the original 350-step budget. This focused stress test asks whether the VAE contrast persists when all three arms receive 1050 optimizer updates.

- Centered target-only iTransformer-lite, ETTh1, same 10% slice, train-only scaler, 96/24 windows, Adam 0.001, batch 64; same Phase 21 source and data hashes and GPU environment.
- Fixed subset: model seeds 0–4, preserved Phase 21 VAE pools 0–1. One step-only and one duplicated-real control per seed, two VAE fits per seed: 20 fits, not 100 independent observations. No new generator fit. No seed/pool substitution or sign-based stopping.
- Single trajectory per fit, nested budgets 350 and 1050, validation every 5 steps; coarse subset every 35 steps. Earliest minimum validation MSE per budget and grid. Evaluate the four selected states only after training, never select by test. RNG isolation matches Phase 21. The same-run 350-step result is the primary short-budget comparator; report maximum absolute validation prefix discrepancy against the archived Phase 21 record (allclose rtol=1e-5, atol=1e-7). A mismatch is disclosed, not treated as byte-identical replay or used to omit an unfavorable fit.
- Paired MSE/MAE changes vs both controls, absolute forecasting adequacy references, hierarchical median percentage changes (median across seeds within each pool, then across pools). No iid inference on crossed pairs. Conditional on this subset and the same test period. Report all findings even if the advantage vanishes. Not a full reevaluation of the historical 12,294-run archive or a multi-device wall-clock experiment.
- Source archives read-only. New output `results/asoc_revision/phase24b_long_budget`; atomic per-fit records and origin arrays, resume with same code/protocol/environment. One writer only. Do not edit code or environment during the campaign. No GitHub Actions.

PowerShell from repository root with `sli_2` active:

```powershell
python -m unittest discover -s tests -p 'test_asoc_phase24b_long_budget.py' -v
python -m scripts.asoc_phase24b_long_budget --dry-run
python -m scripts.asoc_phase24b_long_budget --gpu-index 0 --limit 4
python -m scripts.asoc_phase24b_long_budget --dry-run
# After technical checks (not based on sign), finish fixed grid:
python -m scripts.asoc_phase24b_long_budget --gpu-index 0
Compress-Archive -Path .\results\asoc_revision\phase24b_long_budget -DestinationPath .\ASOC_Phase24B_Results.zip
```

The dry-run requires Phase 21 records/origins/pools and original data/preflight references. CPU toy tests verify checkpoint logic and reporting, not full GPU integration. Runtime is not guaranteed. The pilot's records count toward the final fixed grid; a partial report is not a conclusion.
