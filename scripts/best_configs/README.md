# Best Configs

`scripts/search_multivar.py` writes the best per-dataset configuration here
after real runs. Dry runs do not update this directory.

Version 1 intentionally does not tune AP loss weight. It only searches ordinary
model, threshold, and training hyperparameters.
