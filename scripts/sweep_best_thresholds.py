import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from search_multivar_v2 import (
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


DEFAULT_SOURCE_BEST_DIR = REPO_ROOT / "scripts" / "best_configs"
DEFAULT_RESULT_ROOT = REPO_ROOT / "result" / "threshold_sweep_best"
DEFAULT_OUTPUT_BEST_DIR = REPO_ROOT / "scripts" / "best_configs_threshold_sweep"
SUMMARY_FIELDS = [
    "search_run_id",
    "run_index",
    "dataset",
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
    "model_save_path",
    "checkpoint_name",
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Re-evaluate saved v1 best checkpoints with a wider threshold sweep."
    )
    parser.add_argument("--source-best-dir", type=Path, default=DEFAULT_SOURCE_BEST_DIR)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--python", type=Path, default=FUKAN_PYTHON)
    parser.add_argument("--result-root", type=Path, default=DEFAULT_RESULT_ROOT)
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument("--output-best-dir", type=Path, default=DEFAULT_OUTPUT_BEST_DIR)
    parser.add_argument("--best-metric", type=str, default="pa_f_score")
    parser.add_argument("--threshold-sweep", type=str, default=None)
    return parser.parse_args(argv)


def command_arg(command, name):
    flag = f"--{name}"
    for index, part in enumerate(command):
        if part == flag and index + 1 < len(command):
            return command[index + 1]
    return None


def load_source_best_configs(source_best_dir, datasets=None):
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


def build_command(python_path, payload, run_root, threshold_sweep):
    params = dict(payload.get("params", {}))
    result = payload.get("result", {})
    original_command = payload.get("command", [])
    original_result_root = command_arg(original_command, "result_root")
    checkpoint_name = command_arg(original_command, "checkpoint_name")
    if not original_result_root or not checkpoint_name:
        raise ValueError(f"missing result_root/checkpoint_name for {payload.get('dataset')}")

    data_path = str(result.get("data_path") or params.get("dataset") or payload.get("dataset"))
    model_save_path = Path(original_result_root) / data_path / "checkpoints"
    fallback_ratio = threshold_sweep.split(",")[-1]
    command = [
        str(python_path),
        str(REPO_ROOT / "main.py"),
        "--mode",
        "test",
        "--dataset",
        str(params.get("dataset") or payload.get("dataset")),
        "--data_path",
        data_path,
        "--result_root",
        str(run_root),
        "--model_save_path",
        str(model_save_path),
        "--checkpoint_name",
        str(checkpoint_name),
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
    return command, model_save_path, checkpoint_name


def append_summary(summary_path, row):
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_path.exists() or summary_path.stat().st_size == 0
    with open(summary_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def write_best_runner(best_dir):
    best_files = sorted(p for p in best_dir.glob("*.json") if p.name != "README.md")
    lines = ["@echo off", "setlocal", "cd /d %~dp0\\..\\..", ""]
    for path in best_files:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        command = payload.get("command", [])
        if command:
            lines.append(" ".join(quote_cmd_part(part) for part in command))
    lines.append("")
    with open(best_dir / "run_best_threshold_sweep.bat", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def maybe_update_best(best_dir, payload, source_path, result_row, command, metric_name, target):
    metric = parse_float(result_row.get(metric_name))
    if metric is None:
        return
    best_dir.mkdir(parents=True, exist_ok=True)
    readme_path = best_dir / "README.md"
    if not readme_path.exists():
        with open(readme_path, "w", encoding="utf-8") as f:
            f.write("# Best Configs Threshold Sweep\n\n")
            f.write("These configs reuse saved checkpoints and only sweep thresholds.\n")

    dataset = payload.get("dataset") or source_path.stem
    best_path = best_dir / f"{dataset}.json"
    old_metric = None
    if best_path.exists():
        with open(best_path, "r", encoding="utf-8") as f:
            old = json.load(f)
        old_metric = parse_float(old.get("metric_value"))
    if old_metric is not None and metric <= old_metric:
        return

    delta = metric - target if target is not None else None
    updated = {
        "dataset": dataset,
        "metric": metric_name,
        "metric_value": metric,
        "source_best_config": str(source_path),
        "source_metric_value": payload.get("metric_value"),
        "target_fukan_f_score": target,
        "delta_to_fukan": delta,
        "best_threshold_ratio": result_row.get("anormly_ratio"),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "params": payload.get("params", {}),
        "command": command,
        "result": result_row,
        "notes": "Checkpoint reused from v1 best config; only threshold_sweep was evaluated.",
    }
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2, ensure_ascii=False)
    write_best_runner(best_dir)


def run_one(source_path, payload, run_index, args, search_run_id, summary_path, threshold_sweep):
    dataset = payload.get("dataset") or source_path.stem
    run_name = f"{run_index:05d}_{dataset}"
    run_root = args.result_root / "runs" / search_run_id / run_name
    stdout_log = run_root / "stdout.log"
    command, model_save_path, checkpoint_name = build_command(args.python, payload, run_root, threshold_sweep)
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
    target = TARGET_FUKAN_F_SCORE.get(dataset)
    metric = parse_float(result_row.get(args.best_metric))
    delta = metric - target if metric is not None and target is not None else None
    params = payload.get("params", {})

    row = {
        "search_run_id": search_run_id,
        "run_index": run_index,
        "dataset": dataset,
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
        "model_save_path": str(model_save_path),
        "checkpoint_name": str(checkpoint_name),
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
    if process.returncode == 0 and result_row:
        maybe_update_best(args.output_best_dir, payload, source_path, result_row, command, args.best_metric, target)
    print(f"[{status}] #{run_index:05d} {dataset} -> {stdout_log}")


def main(argv=None):
    args = parse_args(argv)
    if not args.python.exists():
        raise FileNotFoundError(f"fukan python not found: {args.python}")
    threshold_sweep = threshold_sweep_text(parse_threshold_sweep(args.threshold_sweep))
    records = load_source_best_configs(args.source_best_dir, args.datasets)
    selected = records[int(args.start_index) :]
    if args.max_runs is not None:
        selected = selected[: int(args.max_runs)]

    search_run_id = args.run_id or time.strftime("%Y%m%d_%H%M%S", time.localtime())
    summary_path = args.summary or (args.result_root / "summary.csv")
    print(f"source best dir: {args.source_best_dir}")
    print(f"total checkpoint sweeps: {len(records)} | selected: {len(selected)}")
    print(f"threshold sweep: {threshold_sweep}")
    print(f"summary: {summary_path}")
    print("This stage loads saved checkpoints and does not train.")

    for offset, (source_path, payload) in enumerate(selected):
        run_index = int(args.start_index) + offset
        run_one(source_path, payload, run_index, args, search_run_id, summary_path, threshold_sweep)


if __name__ == "__main__":
    main()
