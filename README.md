# Synthetic Data Augmentation for Time-Series Forecasting: An Empirical Reassessment under Matched Optimization Budgets

Research code for the revised empirical study. The historic SLI name remains in source identifiers. The 12,294-run fixed-epoch archive is historical, not a fully step-matched replication. The revised results are configuration-specific; the historical H4 rule is not validated. Contaminated Weather 25% and 100% records are archival only.

## Reproduction and results

The [supplementary data and reproduction guide](reproducibility/major_revision_2/README.md) links the principal tables to scripts, configurations, seeds, pools, checkpoints and result files. [Table-to-artifact index](reproducibility/major_revision_2/table_artifact_index.csv), [experiment map](reproducibility/major_revision_2/experiment_map.csv), and [fit/checkpoint index](reproducibility/major_revision_2/fit_checkpoint_index.csv) are provided. Run the derived-table verification from the repository root:

```bash
python reproducibility/major_revision_2/check_tables.py
```

The verifier checks the printed values of Tables 10–13, not a fresh training run. The full experimental procedure and limitations, including conditional access to earlier references and persisted historical pools, are in the reproduction guide. The executed second-round code snapshot is `850ed693fd8470f46a3d9d41204de0b275438b14`; the later repository revision adds documentation and derived evidence, not new training results.

## Environment and data

```bash
conda create -n sli python=3.11 -y
conda activate sli
pip install -r requirements.txt
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==2.4.6 pandas==3.0.3 scipy==1.17.1
```

Use the recorded per-run protocol and environment. Published architecture runs use a separate environment with `einops==0.8.1` and `reformer-pytorch==1.4.4`. Place independently obtained raw inputs under:

```text
data/real/weather/weather.csv
data/real/traffic/traffic.csv
data/real/electricity/ETTh1.csv
data/real/epias/ptf.csv
```

Benchmark sources: Autoformer benchmark distribution and [ETDataset](https://github.com/zhouhaoyi/ETDataset). EPİAŞ: Transparency Platform hourly PTF export. Preserve the original arrays and raw versions; compare the SHA-256 recorded in the audit metadata. Redistribution rights and exact download provenance for all historical inputs are not established; this revision adds no raw inputs or generator pool binaries.

## Experimental layers

| Layer | Entry points |
|---|---|
| Historical fixed-epoch archive | `scripts.validate_backbone`, `scripts.run_baselines`, `scripts.run_augmented`, `scripts.run_real`, `src.sli` |
| Matched controls and real domains | `scripts.asoc_budget_matrix`, `scripts.asoc_budget_report`, `scripts.asoc_real_matrix`, `scripts.asoc_real_report` |
| Centered replication | `scripts.asoc_phase21_replication` |
| Data audit | `scripts.asoc_phase22_data_quality` |
| Conditional temporal uncertainty | `scripts.asoc_phase23_temporal_uncertainty` |
| Validation and long budget | `scripts.asoc_phase24_optimization_adequacy`, `scripts.asoc_phase24b_long_budget` |
| Published architecture sensitivity | `scripts.asoc_phase25_published` |
| Descriptive audits and corrected Weather | `scripts.asoc_phase26_descriptors`, `scripts.asoc_phase26b_weather_clean`, `scripts.asoc_phase26c_weather_forecast` |

The original fixed-epoch experiments preceded the targeted post-review analyses. Some follow-up settings were fixed before their own runs, not preregistered independent studies. See the protocol documents in `docs/` and the supplementary experiment map. Do not interpret shared model/pool pairs as independent datasets.

## Tables 10–13

Follow the [step-by-step commands and prerequisites](reproducibility/major_revision_2/README.md#executable-path-repository-root). Strict historical preflight requires local reference and persisted-pool artifacts; do not disable it. The provided CSVs permit immediate inspection and numerical aggregation; an independent public-only fresh rerun has not yet been demonstrated.
