# Phase 22 — Round 2 preprocessing audit

Reviewer IDs: ROUND2-R2.1, ROUND2-R6.7. Starting commit: `1d40344d9926c4c0db1cffffa76f4fdf7131ccd8`.

This is a read-only reconstruction of the historical `scripts/prepare_real.py` pipeline, not a correction of the datasets. It does not train models, regenerate NPY files, change earlier results or decide which evidence is admissible. Do not rerun `scripts.prepare_real` over the original arrays.

## Run (PowerShell, repo root)

```powershell
conda activate sli_2
python -m unittest discover -s tests -p 'test_asoc_phase22_data_quality.py' -v
python -m scripts.asoc_phase22_data_quality
```

Output: `results/asoc_revision/phase22_data_quality/audit.json`. The CLI refuses to overwrite an existing file. For repeat checks, specify a new `--output results/asoc_revision/phase22_data_quality/audit_02.json`. Input defaults to `data/real`; `--data-dir` may point at another copy. Exit 2 indicates incomplete reconstruction, missing files or an invalid prepared array; the partial audit is still written if possible. `complete=true` means reconstruction succeeded, NOT that the data are clean. No GPU required.

## Audit scope

- Weather, Traffic, ETTh1 (`electricity`), EPİAŞ. Historical 3-channel arrays and their respective raw CSVs; not the optional `*_scarce.npy` variants. For target-only evidence, inspect column 0 and its provenance; auxiliary-channel results need separate evidence admission.
- Record raw and prepared SHA-256, historical raw-to-array equality, timestamp order/duplicates/gaps, missing/non-numeric/infinite values, known numeric sentinel `-9999`, selected columns, fill-source indices and dates. Other possible sentinel codes are not assumed without source documentation.
- Benchmark forward then backward fill matches original pipeline. A future source is explicitly flagged; a split-crossing future source and a fill source preceding the selected training slice are separately counted. Future fills are potential information violations, including imputed inputs/labels, not a determination that every affected row enters a particular window. Missing locations use zero-based raw rows. For EPİAŞ, missing and duplicate rows are recorded before removal; regime indices apply to the retained rows. No EPİAŞ imputation is performed. Cadence is checked in naive local timestamps, not interpreted as a DST correction.
- The original correlation-based covariate selection uses the entire first 70% training span, not only the scarce slice. This is reported, not silently repaired. It does not feed the target-only Phase 21 model.
- Regimes follow `src/data.py` with 70/10/20 split, 96 lookback, 24 horizon, last 10%, 25%, or 100% of training. Validation/test histories may legitimately use preceding observations; labels stay in their own partitions. Statistics excluding -9999 are diagnostic deletion-only summaries, NOT corrected arrays, models, or predictability measures. Historical scaler statistics are also reported in float32.
- All anomalous columns and selected columns get detailed audits. Other columns have no detected NaN, infinity or -9999 under the parser. The audit does not certify all dataset-specific quality issues or prove absence of leakage beyond its checks.

## Evidence disposition

Use this report with the Phase 21 fingerprints and previous experiment protocols to identify valid active target segments. Contaminated full-history Weather outcomes remain archival only unless supported by corrected-data experiments. Do not count audit completion as reviewer closure. This audit does not establish recovery of historical VAE pools (separate reproducibility task). Preserve old files. Do not publish private audit outputs or raw third-party data without checking permissions.
