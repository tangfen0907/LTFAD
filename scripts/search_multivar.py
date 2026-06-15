import argparse
import csv
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
FUKAN_PYTHON = Path(r"D:\ProgramData\anaconda3\envs\fukan\python.exe")
DEFAULT_GRID = REPO_ROOT / "scripts" / "grids" / "multivar_v1.json"
DEFAULT_RESULT_ROOT = REPO_ROOT / "result" / "search_multivar"
DEFAULT_BEST_DIR = REPO_ROOT / "scripts" / "best_configs"
DEFAULT_DATASETS = [
    "SKAB",
    "GECCO",
    "PUMP",
    "HAI",
    "WADI",
    "Genesis",
    "SMAP",
    "SWAT",
    "PSM",
    "MSL",
    "SMD",
]
FORBIDDEN_GRID_KEYS = {
    "ap_loss_weight",
    "ap_loss_mode",
    "local_loss_weight",
    "prototype_loss_weight",
    "prototype_consistency_weight",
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
        description="Batch search for LTFAD multivariate datasets using the fukan conda environment."
    )
    parser.add_argument("--grid", type=Path, default=DEFAULT_GRID)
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
    return parser.parse_args(argv)


def load_grid(path):
    with open(path, "r", encoding="utf-8") as f:
        grid = json.load(f)
    validate_grid_keys(grid.get("global_grid", {}), "global_grid")
    for dataset, dataset_grid in grid.get("dataset_grid", {}).items():
        validate_grid_keys(dataset_grid, f"dataset_grid.{dataset}")
    return grid


def validate_grid_keys(values, label):
    forbidden = sorted(set(values.keys()) & FORBIDDEN_GRID_KEYS)
    if forbidden:
        raise ValueError(f"{label} contains forbidden v1 search keys: {', '.join(forbidden)}")


def as_list(value):
    if isinstance(value, list):
        return value
    return [value]


def expand_dataset_grid(dataset, grid):
    global_grid = {key: as_list(value) for key, value in grid.get("global_grid", {}).items()}
    dataset_grid = grid.get("dataset_grid", {}).get(dataset)
    if dataset_grid is None:
        raise KeyError(f"dataset {dataset!r} is missing from dataset_grid")
    merged = dict(global_grid)
    merged.update({key: as_list(value) for key, value in dataset_grid.items()})
    keys = list(merged.keys())
    for values in itertools.product(*(merged[key] for key in keys)):
        params = dict(zip(keys, values))
        params["dataset"] = dataset
        yield params


def iter_runs(grid, datasets):
    for dataset in datasets:
        for params in expand_dataset_grid(dataset, grid):
            yield params


def cli_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_command(python_path, params, result_root, run_index):
    command = [str(python_path), str(REPO_ROOT / "main.py")]
    command += ["--dataset", str(params["dataset"])]
    command += ["--result_root", str(result_root)]
    command += ["--checkpoint_name", f"{params['dataset']}_{run_index:05d}.pt"]
    for key, value in params.items():
        if key == "dataset":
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


def read_latest_result_csv(run_root):
    csv_files = sorted(run_root.rglob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not csv_files:
        return None, {}
    csv_path = csv_files[0]
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return csv_path, {}
    return csv_path, rows[-1]


def parse_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def maybe_update_best(best_dir, dataset, params, result_row, command, metric_name):
    metric = parse_float(result_row.get(metric_name))
    if metric is None:
        return

    best_dir.mkdir(parents=True, exist_ok=True)
    best_path = best_dir / f"{dataset}.json"
    old_metric = None
    if best_path.exists():
        with open(best_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        old_metric = parse_float(old.get("metric_value"))

    if old_metric is not None and metric <= old_metric:
        return

    payload = {
        "dataset": dataset,
        "metric": metric_name,
        "metric_value": metric,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "params": params,
        "command": command,
        "result": result_row,
        "notes": "AP loss weight is not tuned in multivar_v1.",
    }
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    write_best_runner(best_dir)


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
    with open(best_dir / "run_best_multivar.bat", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def quote_cmd_part(part):
    text = str(part)
    if any(ch.isspace() for ch in text):
        return f'"{text}"'
    return text


def run_one(params, run_index, args, search_run_id, summary_path):
    run_name = f"{run_index:05d}_{params['dataset']}"
    run_root = args.result_root / "runs" / search_run_id / run_name
    stdout_log = run_root / "stdout.log"
    command = build_command(args.python, params, run_root, run_index)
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
    result_csv, result_row = read_latest_result_csv(run_root)
    status = "ok" if process.returncode == 0 else "failed"

    row = {
        "search_run_id": search_run_id,
        "run_index": run_index,
        "dataset": params["dataset"],
        "status": status,
        "returncode": process.returncode,
        "duration_sec": f"{duration:.2f}",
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
        "prototype_weight_mode",
        "prototype_weight_temperature",
        "anormly_ratio",
        "lr",
    ]:
        row[key] = params.get(key, "")
    for key in SUMMARY_FIELDS:
        if key in row:
            continue
        row[key] = result_row.get(key, "")
    append_summary(summary_path, row)

    if process.returncode == 0 and result_row:
        maybe_update_best(args.best_dir, params["dataset"], params, result_row, command, args.best_metric)

    print(f"[{status}] #{run_index:05d} {params['dataset']} -> {stdout_log}")


def main(argv=None):
    args = parse_args(argv)
    if not args.python.exists():
        raise FileNotFoundError(f"fukan python not found: {args.python}")

    grid = load_grid(args.grid)
    datasets = args.datasets or grid.get("datasets") or DEFAULT_DATASETS
    invalid = [dataset for dataset in datasets if dataset not in DEFAULT_DATASETS]
    if invalid:
        raise ValueError(f"datasets outside multivar v1 scope: {', '.join(invalid)}")

    all_runs = list(iter_runs(grid, datasets))
    selected_runs = all_runs[int(args.start_index) :]
    if args.max_runs is not None:
        selected_runs = selected_runs[: int(args.max_runs)]

    search_run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S", time.localtime())
    summary_path = args.summary or (args.result_root / "summary.csv")
    print(f"datasets: {', '.join(datasets)}")
    print(f"total runs: {len(all_runs)} | selected runs: {len(selected_runs)}")
    print(f"python: {args.python}")
    print(f"grid: {args.grid}")
    print(f"summary: {summary_path}")
    print("AP loss weight is not searched in v1.")

    for offset, params in enumerate(selected_runs):
        run_index = int(args.start_index) + offset
        run_one(params, run_index, args, search_run_id, summary_path)


if __name__ == "__main__":
    main()
