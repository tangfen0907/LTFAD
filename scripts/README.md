# Experiment Scripts

All scripts use the `fukan` conda environment:

```bat
D:\ProgramData\anaconda3\envs\fukan\python.exe
```

Version 1 searches multivariate datasets only and does not tune AP loss weight.

## Dry Run

```bat
D:\ProgramData\anaconda3\envs\fukan\python.exe scripts\run_multivar_v1_dry_run.py
```

## Real Run

```bat
D:\ProgramData\anaconda3\envs\fukan\python.exe scripts\run_multivar_v1.py
```

Results are summarized in `result\search_multivar\summary.csv`. Per-dataset
best configs are written to `scripts\best_configs` after real runs.
