import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from search_multivar_v2 import (
    DEFAULT_BEST_DIR,
    DEFAULT_THRESHOLD_SWEEP,
    FUKAN_PYTHON,
    REPO_ROOT,
    TARGET_FUKAN_F_SCORE,
    cli_value,
    parse_float,
    parse_threshold_sweep,
    quote_cmd_part,
    read_best_result_csv,
    threshold_sweep_text,
)


DEFAULT_RESULT_ROOT = REPO_ROOT / "result" / "repeat_best_v2"
DEFAULT_REPEAT_SEEDS = [42, 43, 44]
SUMMARY_FIELDS = [
    "search_run_id",
    "run_index",
    "dataset",
    "repeat_seed",
    "status",
    "returncode",
    "duration_sec",
    "source_best_config",
    "source_metric_value",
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
    "anormly_ratio",
    "threshold",
    "raw_f_score",
    "pa_f_score",
    "MCC_score",
    "R_AUC_ROC",
    "R_AUC_PR",
    "VUS_ROC",
    "VUS_PR",
    "params_json",
]
AGGREGATE_FIELDS = [
    "search_run_id",
    "dataset",
    "runs",
    "target_fukan_f_score",
    "pa_f_score_mean",
    "pa_f_score_std",
    "pa_f_score_min",
    "pa_f_score_max",
    "delta_mean_to_fukan",
    "raw_f_score_mean",
    "vus_pr_mean",
    "best_threshold_ratios",
    "source_best_config",
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Repeat selected best configs with multiple seeds to reduce lucky-run risk."
    )
    parser.add_argument("--source-best-dir", type=Path, default=DEFAULT_BEST_DIR)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--seeds", type=str, default=",".join(str(seed) for seed in DEFAULT_REPEAT_SEEDS))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--python", type=Path, default=FUKAN_PYTHON)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--aggregate", type=Path, default=None)
    parser.add_argument("--best-metric", type=str, default="pa_f_score")
    parser.add_argument("--threshold-sweep", type=str, default=None)
    return parser.parse_args(argv)


def parse_seeds(value):
    seeds = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if not seeds:
        raise ValueError("at least one repeat seed is required")
    return seeds


def load_best_configs(source_best_dir, datasets=None):
    dataset_filter = set(datasets or [])
    records = []
    for path in sorted(source_best_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        dataset = payload.get("dataset") or path.stem
        if dataset_filter and dataset not in dataset_filter:
            continue
        records.append((path, payload))
    return records


def build_command(python_path, payload, run_root, run_index, repeat_seed, threshold_sweep):
    dataset = payload.get("dataset")
    params = dict(payload.get("params", {}))
    params["seed"] = repeat_seed
    fallback_ratio = threshold_sweep.split(",")[-1]
    command = [
        str(python_path),
        str(REPO_ROOT / "main.py"),
        "--dataset",
        str(params.get("dataset") or dataset),
        "--result_root",
        str(run_root),
        "--checkpoint_name",
        f"{dataset}_repeat_{repeat_seed}_{run_index:05d}.pt",
        "--threshold_sweep",
        threshold_sweep,
        "--anormly_ratio",
        fallback_ratio,
    ]
    for key in [
        "seed",
        "lr",
        "prototype_top_k",
        "win_size",
        "batch_size",
        "num_epochs",
        "pretrain_encoder_epochs",
        "prototype_k",
        "flatten_conv_channels",
        "prototype_weight_mode",
        "prototype_weight_temperature",
    ]:
        if key in params:
            command += [f"--{key}", cli_value(params[key])]
    return command, params


def append_summary(summary_path, row):
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_path.exists() or summary_path.stat().st_size == 0
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_aggregate(aggregate_path, rows, search_run_id):
    grouped = {}
    for row in rows:
        metric = parse_float(row.get("pa_f_score"))
        if metric is None:
            continue
        grouped.setdefault(row["dataset"], []).append(row)

    aggregate_path.parent.mkdir(parents=True, exist_ok=True)
    with open(aggregate_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AGGREGATE_FIELDS)
        writer.writeheader()
        for dataset, items in sorted(grouped.items()):
            pa_values = [parse_float(item.get("pa_f_score")) for item in items]
            pa_values = [value for value in pa_values if value is not None]
            raw_values = [parse_float(item.get("raw_f_score")) for item in items]
            raw_values = [value for value in raw_values if value is not None]
            vus_values = [parse_float(item.get("VUS_PR")) for item in items]
            vus_values = [value for value in vus_values if value is not None]
            target = TARGET_FUKAN_F_SCORE.get(dataset)
            mean_pa = statistics.mean(pa_values)
            std_pa = statistics.pstdev(pa_values) if len(pa_values) > 1 else 0.0
            delta = mean_pa - target if target is not None else None
            writer.writerow(
                {
                    "search_run_id": search_run_id,
                    "dataset": dataset,
                    "runs": len(pa_values),
                    "target_fukan_f_score": target if target is not None else "",
                    "pa_f_score_mean": f"{mean_pa:.6f}",
                    "pa_f_score_std": f"{std_pa:.6f}",
                    "pa_f_score_min": f"{min(pa_values):.6f}",
                    "pa_f_score_max": f"{max(pa_values):.6f}",
                    "delta_mean_to_fukan": f"{delta:.6f}" if delta is not None else "",
                    "raw_f_score_mean": f"{statistics.mean(raw_values):.6f}" if raw_values else "",
                    "vus_pr_mean": f"{statistics.mean(vus_values):.6f}" if vus_values else "",
                    "best_threshold_ratios": ",".join(str(item.get("anormly_ratio", "")) for item in items),
                    "source_best_config": items[0].get("source_best_config", ""),
                }
            )


def run_one(source_path, payload, repeat_seed, run_index, args, search_run_id, summary_path, threshold_sweep):
    dataset = payload.get("dataset") or source_path.stem
    run_name = f"{run_index:05d}_{dataset}_seed{repeat_seed}"
    run_root = args.result_root / "runs" / search_run_id / run_name
    stdout_log = run_root / "stdout.log"
    command, params = build_command(args.python, payload, run_root, run_index, repeat_seed, threshold_sweep)
    command_text = " ".join(quote_cmd_part(part) for part in command)

    if args.dry_run:
        print(command_text)
        return None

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
    target = TARGET_FUKAN_F_SCORE.get(dataset)
    metric = parse_float(result_row.get(args.best_metric))
    delta = metric - target if metric is not None and target is not None else None

    row = {
        "search_run_id": search_run_id,
        "run_index": run_index,
        "dataset": dataset,
        "repeat_seed": repeat_seed,
        "status": status,
        "returncode": process.returncode,
        "duration_sec": f"{duration:.2f}",
        "source_best_config": str(source_path),
        "source_metric_value": payload.get("metric_value", ""),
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
        "prototype_weight_mode",
        "prototype_weight_temperature",
    ]:
        row[key] = params.get(key, "")
    for key in SUMMARY_FIELDS:
        if key in row:
            continue
        row[key] = result_row.get(key, "")
    append_summary(summary_path, row)
    print(f"[{status}] #{run_index:05d} {dataset} seed={repeat_seed} -> {stdout_log}")
    return row


def main(argv=None):
    args = parse_args(argv)
    if not args.python.exists():
        raise FileNotFoundError(f"fukan python not found: {args.python}")
    threshold_sweep = threshold_sweep_text(parse_threshold_sweep(args.threshold_sweep))
    seeds = parse_seeds(args.seeds)
    records = load_best_configs(args.source_best_dir, args.datasets)
    planned = [(source_path, payload, seed) for source_path, payload in records for seed in seeds]
    selected = planned[int(args.start_index) :]
    if args.max_runs is not None:
        selected = selected[: int(args.max_runs)]

    search_run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S", time.localtime())
    summary_path = args.summary or (args.result_root / "summary.csv")
    aggregate_path = args.aggregate or (args.result_root / "aggregate.csv")
    print(f"source best dir: {args.source_best_dir}")
    print(f"seeds: {', '.join(str(seed) for seed in seeds)}")
    print(f"total repeat runs: {len(planned)} | selected: {len(selected)}")
    print(f"threshold sweep: {threshold_sweep}")
    print(f"summary: {summary_path}")
    print(f"aggregate: {aggregate_path}")

    written_rows = []
    for offset, (source_path, payload, repeat_seed) in enumerate(selected):
        run_index = int(args.start_index) + offset
        row = run_one(source_path, payload, repeat_seed, run_index, args, search_run_id, summary_path, threshold_sweep)
        if row is not None:
            written_rows.append(row)
    if written_rows and not args.dry_run:
        write_aggregate(aggregate_path, written_rows, search_run_id)


if __name__ == "__main__":
    main()
