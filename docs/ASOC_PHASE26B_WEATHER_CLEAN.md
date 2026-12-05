# Phase 26B — Weather preprocessing repair (R2.1 / R6.7)

This additive target-only preprocessing diagnostic is not a corrected forecasting experiment. It leaves the historical CSV, NPY and all results unchanged. The Phase 22 audit identified 50 target -9999 values, a duplicate timestamp and a 100-minute interval (nine absent timestamps). All are before the original 10% training start. Historical 25% and 100% results and affected cross-regime descriptors remain excluded from substantive inference, regardless of any later new results.

Policy fixed before the corrected experiment: keep the first duplicate observation, regularize to a ten-minute grid, and fill sentinel/missing timestamps using the immediately preceding valid observation, exclusively in training. No backward/interpolated future fill. Preserve original train/validation and validation/test boundary timestamps, and original regime start timestamps (not recomputed fractions of corrected row count). A regime must not borrow repair donors from excluded history. Validation/test target values and timestamps, and the complete original 10% target segment, must remain exactly unchanged. Only the target channel is repaired; no claim about multivariate results. Forward-filled values are imputed, not measured ground truth. Sensitivity to imputation and duplicate choice is not assessed here.

Run in `sli_2` from the repository root:

```powershell
python -m unittest discover -s tests -p 'test_asoc_phase26b_weather_clean.py' -v
python -m scripts.asoc_phase26b_weather_clean
Compress-Archive -Path .\results\asoc_revision\phase26b_weather_clean -DestinationPath .\ASOC_Phase26B_Weather_Clean.zip
```

Expected new output: NPZ with target, timestamp (nanoseconds), repair flags (0 observed, 1 sentinel, 2 missing timestamp), and donor index; repair and duplicate CSVs and hash-indexed audit JSON. Input hashes fixed to Phase 22. No training, no external calls, no GitHub Actions. Unit tests use a toy series; real data must be verified locally before deciding whether to conduct a separate corrected forecasting sensitivity study. Do not publish raw/derived dataset files without confirming redistribution terms.
