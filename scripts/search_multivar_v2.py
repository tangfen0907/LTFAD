import argparse
import csv
import itertools
import json
import math
import subprocess
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FUKAN_PYTHON = Path(r"D:\ProgramData\anaconda3\envs\fukan\python.exe")
DEFAULT_RESULT_ROOT = REPO_ROOT / "result" / "search_multivar_v2"
DEFAULT_BEST_DIR = REPO_ROOT / "scripts" / "best_configs_v2"
DEFAULT_DATASETS = [
    "HAI",
    "Genesis",
    "SKAB",
    "MSL",
    "PSM",
    "SMD",
    "PUMP",
    "SWAT",
    "GECCO",
    "WADI",
    "SMAP",
]
DEFAULT_THRESHOLD_SWEEP = [
    0.100,
    0.200,
    0.300,
    0.400,
    0.500,
    0.600,
    0.700,
    0.750,
    0.800,
    0.850,
    0.875,
    0.900,
    0.925,
    0.940,
    0.950,
    0.960,
    0.970,
    0.975,
    0.980,
    0.985,
    0.990,
    0.992,
    0.994,
    0.995,
    0.996,
    0.997,
    0.998,
    0.999,
]
TARGET_FUKAN_F_SCORE = {
    "SKAB": 0.9998,
    "GECCO": 0.6914,
    "PUMP": 0.9982,
    "HAI": 0.9506,
    "WADI": 0.9828,
    "Genesis": 0.8421,
    "SMAP": 0.9710,
    "SWAT": 0.9759,
}
FORBIDDEN_PARAM_KEYS = {
    "ap_loss_weight",
    "ap_loss_mode",
    "local_loss_weight",
    "prototype_loss_weight",
    "prototype_consistency_weight",
    "prototype_init_mode",
    "score_agg",
    "eval_score_agg",
    "score_source",
}
SUMMARY_FIELDS = [
    "search_run_id",
    "run_index",
    "dataset",
    "status",
    "returncode",
    "duration_sec",
    "tier",
    "target_fukan_f_score",
    "delta_to_fukan",
    "threshold_sweep",
    "result_csv",
    "stdout_log",
    "command",
    "seed",
    "win_size",
    "batch_size",
    "num_epochs",
    "pretrain_encoder_epochs",
    "prototype_k",
    "prototype_top_k",
    "flatten_conv_channels",
    "prototype_weight_mode",
    "prototype_weight_temperature",
    "flatten_use_half_context",
    "anormly_ratio",
    "lr",
    "threshold",
    "raw_f_score",
    "pa_f_score",
    "MCC_score",
    "R_AUC_ROC",
    "R_AUC_PR",
    "VUS_ROC",
    "VUS_PR",
    "score_mean",
    "score_std",
    "score_max",
    "params_json",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="V2 LTFAD multivariate search with post-training threshold sweep."
    )
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--python", type=Path, default=FUKAN_PYTHON)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--best-dir", type=Path, default=DEFAULT_BEST_DIR)
    parser.add_argument("--best-metric", type=str, default="pa_f_score")
    parser.add_argument("--threshold-sweep", type=str, default=None)
    return parser.parse_args(argv)


def cli_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def quote_cmd_part(part):
    text = str(part)
    if any(ch.isspace() for ch in text):
        return f'"{text}"'
    return text


def parse_threshold_sweep(value):
    if value is None or value == "":
        ratios = DEFAULT_THRESHOLD_SWEEP
    else:
        ratios = [float(part.strip()) for part in str(value).split(",") if part.strip()]
    normalized = []
    for ratio in ratios:
        if ratio < 0.0 or ratio > 1.0:
            raise ValueError(f"threshold ratio must be between 0 and 1: {ratio}")
        normalized.append(round(float(ratio), 3))
    return sorted(dict.fromkeys(normalized))


def threshold_sweep_text(ratios):
    return ",".join(f"{ratio:.3f}" for ratio in ratios)


def parse_float(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(result):
        return None
    return result


def product_candidates(dataset, tier, fixed, grid):
    keys = list(grid.keys())
    for values in itertools.product(*(grid[key] for key in keys)):
        params = {
            "dataset": dataset,
            "tier": tier,
            "seed": 42,
            "lr": 0.0002,
            "batch_size": 128,
            "prototype_weight_mode": "learned_linear",
            "prototype_weight_temperature": 1.0,
        }
        params.update(fixed)
        params.update(dict(zip(keys, values)))
        yield params


def dedupe_candidates(candidates):
    seen = set()
    result = []
    for params in candidates:
        forbidden = sorted(set(params.keys()) & FORBIDDEN_PARAM_KEYS)
        if forbidden:
            raise ValueError(f"{params['dataset']} contains forbidden keys: {', '.join(forbidden)}")
        key_payload = {key: value for key, value in params.items() if key != "tier"}
        key = json.dumps(key_payload, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        result.append(params)
    return result


def build_candidates_legacy():
    candidates = []

    candidates.extend(
        product_candidates(
            "HAI",
            "small",
            {"win_size": 10, "flatten_conv_channels": 64},
            {
                "num_epochs": [5, 10],
                "pretrain_encoder_epochs": [0, 3],
                "prototype_k": [80, 100],
                "prototype_top_k": [3, 5],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "HAI",
            "small",
            {
                "win_size": 10,
                "pretrain_encoder_epochs": 3,
                "prototype_top_k": 3,
                "flatten_conv_channels": 96,
            },
            {
                "num_epochs": [5, 10],
                "prototype_k": [80, 100],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "PUMP",
            "small",
            {"win_size": 10, "num_epochs": 10},
            {
                "pretrain_encoder_epochs": [0, 2],
                "prototype_k": [80, 100],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "PUMP",
            "small",
            {
                "win_size": 20,
                "num_epochs": 10,
                "pretrain_encoder_epochs": 2,
                "prototype_top_k": 3,
                "flatten_conv_channels": 64,
            },
            {"prototype_k": [80, 100]},
        )
    )

    candidates.extend(
        product_candidates(
            "SWAT",
            "medium",
            {"pretrain_encoder_epochs": 0},
            {
                "win_size": [10, 20],
                "num_epochs": [5, 10, 15],
                "prototype_k": [80, 100],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "MSL",
            "medium",
            {
                "pretrain_encoder_epochs": 0,
                "flatten_conv_channels": 64,
                "prototype_weight_mode": "temperature",
            },
            {
                "win_size": [10, 20],
                "num_epochs": [10, 15],
                "prototype_k": [80, 100, 120],
                "prototype_top_k": [3, 5],
                "prototype_weight_temperature": [0.01, 0.02, 0.05],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "PSM",
            "medium",
            {"pretrain_encoder_epochs": 0},
            {
                "win_size": [10, 20],
                "num_epochs": [10, 15],
                "prototype_k": [80, 100, 120],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "SMD",
            "medium",
            {"win_size": 20},
            {
                "num_epochs": [5, 10, 15],
                "pretrain_encoder_epochs": [0, 2],
                "prototype_k": [50, 80, 100],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "GECCO",
            "large",
            {},
            {
                "win_size": [10, 20],
                "num_epochs": [10, 15],
                "pretrain_encoder_epochs": [0, 2],
                "prototype_k": [50, 80, 100],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "WADI",
            "large",
            {"pretrain_encoder_epochs": 0},
            {
                "win_size": [10, 20],
                "num_epochs": [10, 15],
                "prototype_k": [80, 100, 120],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "SMAP",
            "large",
            {"pretrain_encoder_epochs": 0},
            {
                "win_size": [10, 20],
                "num_epochs": [5, 10],
                "prototype_k": [100, 120],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SMAP",
            "large",
            {"win_size": 20, "pretrain_encoder_epochs": 0, "lr": 0.0001},
            {
                "num_epochs": [5, 10],
                "prototype_k": [100, 120],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    candidates.extend(
        product_candidates(
            "SKAB",
            "large",
            {
                "win_size": 20,
                "flatten_conv_channels": 64,
                "prototype_weight_mode": "temperature",
            },
            {
                "num_epochs": [20, 30],
                "pretrain_encoder_epochs": [5, 8],
                "prototype_k": [80, 120],
                "prototype_top_k": [3, 5],
                "prototype_weight_temperature": [0.01, 0.02, 0.05],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SKAB",
            "large",
            {
                "win_size": 20,
                "pretrain_encoder_epochs": 5,
                "prototype_weight_mode": "learned_linear",
                "prototype_weight_temperature": 1.0,
            },
            {
                "num_epochs": [20, 30],
                "prototype_k": [80, 120],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    return dedupe_candidates(candidates)


def build_candidates():
    candidates = []

    # HAI: already close to FuKAN, tune around the current best window/pretrain.
    candidates.extend(
        product_candidates(
            "HAI",
            "small",
            {
                "win_size": 10,
                "prototype_k": 80,
                "prototype_top_k": 3,
                "flatten_conv_channels": 64,
            },
            {
                "num_epochs": [5, 10, 15],
                "pretrain_encoder_epochs": [3, 5],
                "lr": [0.0001, 0.0002],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "HAI",
            "small",
            {
                "win_size": 10,
                "num_epochs": 5,
                "pretrain_encoder_epochs": 3,
                "lr": 0.0002,
            },
            {
                "prototype_k": [50, 80, 100],
                "prototype_top_k": [1, 3],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    # Genesis: already above FuKAN, keep a tiny confirmation grid.
    candidates.extend(
        product_candidates(
            "Genesis",
            "small",
            {
                "win_size": 20,
                "pretrain_encoder_epochs": 0,
                "flatten_conv_channels": 64,
                "lr": 0.0002,
            },
            {
                "num_epochs": [20, 30],
                "prototype_k": [50, 80],
                "prototype_top_k": [3, 5],
            },
        )
    )

    # SKAB: best threshold moved lower and is near target, so tune gently around the stable plateau.
    candidates.extend(
        product_candidates(
            "SKAB",
            "small",
            {
                "win_size": 20,
                "flatten_conv_channels": 64,
                "prototype_weight_mode": "temperature",
            },
            {
                "num_epochs": [20, 30],
                "pretrain_encoder_epochs": [5, 8],
                "prototype_k": [80, 120],
                "prototype_top_k": [1, 3],
                "prototype_weight_temperature": [0.01, 0.02],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SKAB",
            "small",
            {
                "win_size": 20,
                "pretrain_encoder_epochs": 5,
                "prototype_weight_mode": "learned_linear",
                "prototype_weight_temperature": 1.0,
            },
            {
                "num_epochs": [20, 30],
                "prototype_k": [80, 120],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    # MSL: good but not at the comparison-table LTFAD level; emphasize temperature weighting and longer context.
    candidates.extend(
        product_candidates(
            "MSL",
            "medium",
            {
                "pretrain_encoder_epochs": 0,
                "flatten_conv_channels": 64,
                "prototype_weight_mode": "temperature",
            },
            {
                "win_size": [20, 50],
                "num_epochs": [10, 15, 20],
                "prototype_k": [80, 120],
                "prototype_top_k": [3, 5],
                "prototype_weight_temperature": [0.01, 0.02, 0.05],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "MSL",
            "medium",
            {"win_size": 20, "prototype_weight_mode": "learned_linear"},
            {
                "num_epochs": [15, 20],
                "pretrain_encoder_epochs": [0, 2],
                "prototype_k": [80, 120, 160],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )

    # PSM: needs better model quality, but keep the grid medium-sized.
    candidates.extend(
        product_candidates(
            "PSM",
            "medium",
            {"pretrain_encoder_epochs": 0, "lr": 0.0002},
            {
                "win_size": [10, 20, 30],
                "num_epochs": [10, 15],
                "prototype_k": [80, 120, 160],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "PSM",
            "medium",
            {
                "win_size": 20,
                "num_epochs": 15,
                "prototype_k": 120,
                "prototype_top_k": 5,
                "flatten_conv_channels": 96,
            },
            {
                "pretrain_encoder_epochs": [0, 2, 5],
                "lr": [0.0001, 0.0002],
            },
        )
    )

    # SMD: moderately below the current table result, so try longer context without a huge grid.
    candidates.extend(
        product_candidates(
            "SMD",
            "medium",
            {"win_size": 20, "lr": 0.0002},
            {
                "num_epochs": [10, 15, 20],
                "pretrain_encoder_epochs": [0, 2],
                "prototype_k": [50, 80, 100],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SMD",
            "medium",
            {
                "win_size": 50,
                "num_epochs": 15,
                "pretrain_encoder_epochs": 0,
                "flatten_conv_channels": 64,
            },
            {
                "prototype_k": [80, 120],
                "prototype_top_k": [3, 5],
                "lr": [0.0001, 0.0002],
            },
        )
    )

    # PUMP: current result is far below FuKAN, so test longer windows and more prototypes.
    candidates.extend(
        product_candidates(
            "PUMP",
            "medium",
            {
                "win_size": 10,
                "num_epochs": 10,
                "pretrain_encoder_epochs": 2,
                "lr": 0.0002,
            },
            {
                "prototype_k": [80, 120, 160],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "PUMP",
            "medium",
            {"prototype_top_k": 3, "flatten_conv_channels": 64, "lr": 0.0002},
            {
                "win_size": [20, 30, 50],
                "num_epochs": [10, 15, 20],
                "pretrain_encoder_epochs": [2, 5],
                "prototype_k": [80, 120],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "PUMP",
            "medium",
            {
                "win_size": 20,
                "num_epochs": 15,
                "pretrain_encoder_epochs": 2,
                "prototype_k": 120,
                "prototype_top_k": 5,
                "flatten_conv_channels": 96,
            },
            {"lr": [0.0001, 0.0002]},
        )
    )

    # SWAT: table target is high; expand context/capacity and test pretraining only on a focused block.
    candidates.extend(
        product_candidates(
            "SWAT",
            "medium",
            {"pretrain_encoder_epochs": 0, "lr": 0.0002},
            {
                "win_size": [20, 30, 50],
                "num_epochs": [10, 15],
                "prototype_k": [80, 120, 160],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SWAT",
            "medium",
            {
                "win_size": 20,
                "num_epochs": 10,
                "prototype_k": 80,
                "prototype_top_k": 3,
                "flatten_conv_channels": 64,
            },
            {
                "pretrain_encoder_epochs": [0, 2, 5],
                "lr": [0.0001, 0.0002],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SWAT",
            "medium",
            {
                "win_size": 50,
                "num_epochs": 15,
                "pretrain_encoder_epochs": 0,
                "prototype_k": 120,
                "prototype_top_k": 5,
                "flatten_conv_channels": 96,
                "lr": 0.0002,
            },
            {"flatten_use_half_context": [False, True]},
        )
    )

    # GECCO: far below target, with sharp threshold behavior. Try capacity, top-k shape, temperature, and context.
    candidates.extend(
        product_candidates(
            "GECCO",
            "large",
            {
                "win_size": 10,
                "pretrain_encoder_epochs": 0,
                "flatten_conv_channels": 64,
                "lr": 0.0002,
            },
            {
                "num_epochs": [10, 20, 30],
                "prototype_k": [50, 80, 120],
                "prototype_top_k": [1, 3, 5],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "GECCO",
            "large",
            {"flatten_conv_channels": 64, "lr": 0.0001},
            {
                "win_size": [20, 30],
                "num_epochs": [15, 20],
                "pretrain_encoder_epochs": [0, 2],
                "prototype_k": [80, 120],
                "prototype_top_k": [3, 5],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "GECCO",
            "large",
            {
                "pretrain_encoder_epochs": 0,
                "num_epochs": 15,
                "prototype_top_k": 3,
                "flatten_conv_channels": 64,
                "prototype_weight_mode": "temperature",
            },
            {
                "win_size": [10, 20],
                "prototype_k": [50, 80],
                "prototype_weight_temperature": [0.01, 0.02, 0.05],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "GECCO",
            "large",
            {
                "win_size": 20,
                "num_epochs": 20,
                "pretrain_encoder_epochs": 0,
                "prototype_k": 80,
                "prototype_top_k": 3,
                "flatten_conv_channels": 64,
                "lr": 0.0002,
            },
            {"flatten_use_half_context": [False, True]},
        )
    )

    # WADI: major gap to FuKAN; prioritize longer context and larger prototype capacity.
    candidates.extend(
        product_candidates(
            "WADI",
            "large",
            {"pretrain_encoder_epochs": 0, "lr": 0.0002},
            {
                "win_size": [20, 30, 50],
                "num_epochs": [10, 15],
                "prototype_k": [80, 120, 160],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "WADI",
            "large",
            {
                "win_size": 20,
                "num_epochs": 10,
                "prototype_k": 80,
                "prototype_top_k": 3,
                "flatten_conv_channels": 64,
            },
            {
                "pretrain_encoder_epochs": [0, 2, 5],
                "lr": [0.0001, 0.0002],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "WADI",
            "large",
            {
                "win_size": 50,
                "num_epochs": 15,
                "pretrain_encoder_epochs": 0,
                "prototype_k": 120,
                "prototype_top_k": 5,
                "flatten_conv_channels": 96,
                "lr": 0.0002,
            },
            {"flatten_use_half_context": [False, True]},
        )
    )

    # SMAP: currently the weakest against FuKAN; use larger context and a small batch-size block.
    candidates.extend(
        product_candidates(
            "SMAP",
            "large",
            {"pretrain_encoder_epochs": 0, "lr": 0.0002, "batch_size": 128},
            {
                "win_size": [20, 50, 100],
                "num_epochs": [10, 20],
                "prototype_k": [80, 120, 160],
                "prototype_top_k": [3, 5],
                "flatten_conv_channels": [64, 96],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SMAP",
            "large",
            {
                "win_size": 50,
                "num_epochs": 20,
                "prototype_top_k": 5,
                "flatten_conv_channels": 96,
            },
            {
                "pretrain_encoder_epochs": [0, 2, 5],
                "prototype_k": [120, 160],
                "lr": [0.0001, 0.0002],
                "batch_size": [64, 128],
            },
        )
    )
    candidates.extend(
        product_candidates(
            "SMAP",
            "large",
            {
                "win_size": 50,
                "num_epochs": 20,
                "pretrain_encoder_epochs": 0,
                "prototype_k": 120,
                "prototype_top_k": 5,
                "flatten_conv_channels": 96,
                "lr": 0.0002,
            },
            {"flatten_use_half_context": [False, True]},
        )
    )

    return dedupe_candidates(candidates)


def build_command(python_path, params, result_root, run_index, threshold_sweep):
    command = [str(python_path), str(REPO_ROOT / "main.py")]
    command += ["--dataset", str(params["dataset"])]
    command += ["--result_root", str(result_root)]
    command += ["--checkpoint_name", f"{params['dataset']}_v2_{run_index:05d}.pt"]
    command += ["--threshold_sweep", threshold_sweep]
    fallback_ratio = threshold_sweep.split(",")[-1]
    command += ["--anormly_ratio", fallback_ratio]
    for key, value in params.items():
        if key in {"dataset", "tier"}:
            continue
        command += [f"--{key}", cli_value(value)]
    return command


def append_summary(summary_path, row):
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_path.exists() or summary_path.stat().st_size == 0
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def read_best_result_csv(run_root, metric_name):
    csv_files = sorted(run_root.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not csv_files:
        return None, {}
    csv_path = csv_files[0]
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return csv_path, {}
    rows_with_metric = [(parse_float(row.get(metric_name)), row) for row in rows]
    rows_with_metric = [(metric, row) for metric, row in rows_with_metric if metric is not None]
    if not rows_with_metric:
        return csv_path, rows[-1]
    _, best_row = max(rows_with_metric, key=lambda item: item[0])
    return csv_path, best_row


def write_best_runner(best_dir):
    best_files = sorted(p for p in best_dir.glob("*.json") if p.name != "README.md")
    lines = ["@echo off", "setlocal", "cd /d %~dp0\\..\\..", ""]
    for path in best_files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        command = payload.get("command", [])
        if not command:
            continue
        lines.append(" ".join(quote_cmd_part(part) for part in command))
    lines.append("")
    with open(best_dir / "run_best_multivar_v2.bat", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def maybe_update_best(best_dir, dataset, params, result_row, command, metric_name, target):
    metric = parse_float(result_row.get(metric_name))
    if metric is None:
        return

    best_dir.mkdir(parents=True, exist_ok=True)
    readme_path = best_dir / "README.md"
    if not readme_path.exists():
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write("# Best Configs V2\n\n")
            f.write("V2 trains each model once and sweeps thresholds after scoring.\n")
            f.write("Loss weights and legacy score aggregation options are not tuned.\n")

    best_path = best_dir / f"{dataset}.json"
    old_metric = None
    if best_path.exists():
        with open(best_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        old_metric = parse_float(old.get("metric_value"))

    if old_metric is not None and metric <= old_metric:
        return

    delta = metric - target if target is not None else None
    payload = {
        "dataset": dataset,
        "metric": metric_name,
        "metric_value": metric,
        "target_fukan_f_score": target,
        "delta_to_fukan": delta,
        "best_threshold_ratio": result_row.get("anormly_ratio"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "params": params,
        "command": command,
        "result": result_row,
        "notes": "V2 trains each model once and sweeps thresholds after scoring. Loss weights are not tuned.",
    }
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    write_best_runner(best_dir)


def run_one(params, run_index, args, search_run_id, summary_path, threshold_sweep):
    run_name = f"{run_index:05d}_{params['dataset']}"
    run_root = args.result_root / "runs" / search_run_id / run_name
    stdout_log = run_root / "stdout.log"
    command = build_command(args.python, params, run_root, run_index, threshold_sweep)
    command_text = " ".join(quote_cmd_part(part) for part in command)

    if args.dry_run:
        print(command_text)
        return

    run_root.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(stdout_log, "w", encoding="utf-8", errors="replace") as log:
        process = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    duration = time.time() - started
    result_csv, result_row = read_best_result_csv(run_root, args.best_metric)
    status = "ok" if process.returncode == 0 else "failed"
    target = TARGET_FUKAN_F_SCORE.get(params["dataset"])
    metric = parse_float(result_row.get(args.best_metric))
    delta = metric - target if metric is not None and target is not None else None

    row = {
        "search_run_id": search_run_id,
        "run_index": run_index,
        "dataset": params["dataset"],
        "status": status,
        "returncode": process.returncode,
        "duration_sec": f"{duration:.2f}",
        "tier": params.get("tier", ""),
        "target_fukan_f_score": target if target is not None else "",
        "delta_to_fukan": f"{delta:.6f}" if delta is not None else "",
        "threshold_sweep": threshold_sweep,
        "result_csv": str(result_csv or ""),
        "stdout_log": str(stdout_log),
        "command": command_text,
        "params_json": json.dumps(params, ensure_ascii=False, sort_keys=True),
    }
    for key in [
        "seed",
        "win_size",
        "batch_size",
        "num_epochs",
        "pretrain_encoder_epochs",
        "prototype_k",
        "prototype_top_k",
        "flatten_conv_channels",
        "flatten_use_half_context",
        "prototype_weight_mode",
        "prototype_weight_temperature",
        "lr",
    ]:
        row[key] = params.get(key, "")
    for key in SUMMARY_FIELDS:
        if key in row:
            continue
        row[key] = result_row.get(key, "")
    append_summary(summary_path, row)

    if process.returncode == 0 and result_row:
        maybe_update_best(args.best_dir, params["dataset"], params, result_row, command, args.best_metric, target)

    print(f"[{status}] #{run_index:05d} {params['dataset']} -> {stdout_log}")


def main(argv=None):
    args = parse_args(argv)
    if not args.python.exists():
        raise FileNotFoundError(f"fukan python not found: {args.python}")

    threshold_sweep = threshold_sweep_text(parse_threshold_sweep(args.threshold_sweep))
    datasets = args.datasets or DEFAULT_DATASETS
    invalid = [dataset for dataset in datasets if dataset not in DEFAULT_DATASETS]
    if invalid:
        raise ValueError(f"datasets outside multivar v2 scope: {', '.join(invalid)}")

    all_runs = [params for params in build_candidates() if params["dataset"] in datasets]
    selected_runs = all_runs[int(args.start_index) :]
    if args.max_runs is not None:
        selected_runs = selected_runs[: int(args.max_runs)]

    search_run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S", time.localtime())
    summary_path = args.summary or (args.result_root / "summary.csv")
    print(f"datasets: {', '.join(datasets)}")
    print(f"total model runs: {len(all_runs)} | selected model runs: {len(selected_runs)}")
    print(f"threshold sweep: {threshold_sweep}")
    print(f"python: {args.python}")
    print(f"summary: {summary_path}")
    print("V2 does not search loss weights or legacy score aggregation options.")

    for offset, params in enumerate(selected_runs):
        run_index = int(args.start_index) + offset
        run_one(params, run_index, args, search_run_id, summary_path, threshold_sweep)


if __name__ == "__main__":
    main()
