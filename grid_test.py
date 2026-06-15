import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PYTHON = Path(r"D:\ProgramData\anaconda3\envs\fukan\python.exe")
ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"
RESULT_ROOT = ROOT / "result" / "grid_test_pump_manual_b256"

DATASETS = ["PUMP"]
WIN_SIZES = [5, 10, 20,50,100]
AP_LOSS_WEIGHTS = [0.0, 0.0003, 0.001, 0.003, 0.01]
PROTOTYPE_K_VALUES = [50, 80, 120]
FLATTEN_CONV_CHANNELS = [64, 96]
BATCH_SIZE = 256
PROTOTYPE_TOP_K = 3
PROTOTYPE_WEIGHT_SETTINGS = [
    ("temperature", 0.02),
    ("temperature", 0.05),
    ("temperature", 0.1),
]
CAPTURE_TEST_OUTPUT = False

THRESHOLD_SWEEP = [
    0.995, 0.996, 0.997, 0.998, 0.999,
]


def threshold_text():
    return ",".join(f"{value:.3f}" for value in THRESHOLD_SWEEP)


def data_path_for(dataset):
    if dataset.upper() == "WADI":
        return "WaDi"
    if dataset.upper() == "GENESIS":
        return "Genesis"
    if dataset.upper() == "SWAT":
        return "SWAT"
    return dataset


def train_root(index, dataset):
    return RESULT_ROOT / "runs" / f"{index:05d}_{dataset}" / "train"


def test_root(index, dataset):
    return RESULT_ROOT / "runs" / f"{index:05d}_{dataset}" / "test"


def checkpoint_name(index, dataset):
    return f"grid_{dataset}_{index:05d}.pt"


def checkpoint_path(index, dataset):
    return train_root(index, dataset) / data_path_for(dataset) / "checkpoints" / checkpoint_name(index, dataset)


def model_args(win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature, dataset):
    return [
        "--win_size", str(win_size),
        "--batch_size", str(BATCH_SIZE),
        "--ap_loss_weight", str(ap_loss_weight),
        "--prototype_k", str(prototype_k),
        "--prototype_top_k", str(PROTOTYPE_TOP_K),
        "--prototype_weight_mode", weight_mode,
        "--prototype_weight_temperature", str(weight_temperature),
        "--flatten_conv_channels", str(channels),
    ]


def build_train_command(index, dataset, win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature):
    run_root = train_root(index, dataset)
    return [
        str(PYTHON),
        str(MAIN),
        "--dataset", dataset,
        "--result_root", str(run_root),
        "--checkpoint_name", checkpoint_name(index, dataset),
        "--train_only", "true",
    ] + model_args(win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature, dataset)


def build_test_command(index, dataset, win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature):
    run_root = test_root(index, dataset)
    checkpoint_name = f"grid_{dataset}_{index:05d}.pt"
    sweep = threshold_text()
    return [
        str(PYTHON),
        str(MAIN),
        "--mode", "test",
        "--dataset", dataset,
        "--result_root", str(run_root),
        "--model_save_path", str(checkpoint_path(index, dataset).parent),
        "--checkpoint_name", checkpoint_name,
        "--threshold_sweep", sweep,
        "--anormly_ratio", sweep.split(",")[-1],
    ] + model_args(win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature, dataset)


def result_csv_path(index, dataset):
    return test_root(index, dataset) / data_path_for(dataset) / f"{data_path_for(dataset)}.csv"


def result_csv_complete(index, dataset):
    csv_path = result_csv_path(index, dataset)
    if not csv_path.exists():
        return False

    expected = {round(value, 3) for value in THRESHOLD_SWEEP}
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as exc:
        print(f"UNREADABLE RESULT CSV: {csv_path} ({exc})")
        return False

    found = set()
    for row in rows:
        try:
            found.add(round(float(row.get("anormly_ratio", "")), 3))
        except (TypeError, ValueError):
            continue
    return expected.issubset(found)


def summary_path(dataset):
    return RESULT_ROOT / f"{dataset}_summary.csv"


def robust_summary_path(dataset):
    return RESULT_ROOT / f"{dataset}_robust_summary.csv"


def append_summary(item):
    index, dataset, win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature = item
    csv_path = result_csv_path(index, dataset)
    if not csv_path.exists():
        print(f"MISSING RESULT CSV: {csv_path}")
        return

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"EMPTY RESULT CSV: {csv_path}")
        return

    out_path = summary_path(dataset)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra_fields = [
        "run_index",
        "checkpoint_path",
        "result_csv",
        "grid_win_size",
        "grid_ap_loss_weight",
        "grid_prototype_k",
        "grid_prototype_top_k",
        "grid_prototype_weight_mode",
        "grid_prototype_weight_temperature",
        "grid_flatten_conv_channels",
        "grid_batch_size",
    ]
    fieldnames = extra_fields + list(rows[0].keys())
    write_header = not out_path.exists() or out_path.stat().st_size == 0

    with open(out_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        for row in rows:
            row.update(
                {
                    "run_index": f"{index:05d}",
                    "checkpoint_path": str(checkpoint_path(index, dataset)),
                    "result_csv": str(csv_path),
                    "grid_win_size": win_size,
                    "grid_ap_loss_weight": ap_loss_weight,
                    "grid_prototype_k": prototype_k,
                    "grid_prototype_top_k": PROTOTYPE_TOP_K,
                    "grid_prototype_weight_mode": weight_mode,
                    "grid_prototype_weight_temperature": weight_temperature,
                    "grid_flatten_conv_channels": channels,
                    "grid_batch_size": BATCH_SIZE,
                }
            )
            writer.writerow(row)


def _float_value(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def write_robust_summary(dataset):
    path = summary_path(dataset)
    if not path.exists():
        print(f"MISSING SUMMARY CSV: {path}")
        return

    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"EMPTY SUMMARY CSV: {path}")
        return

    grouped = {}
    for row in rows:
        grouped.setdefault(row.get("run_index", ""), []).append(row)

    ranked = []
    for run_index, run_rows in grouped.items():
        valid_rows = [
            row for row in run_rows
            if row.get("pa_f_score", "") not in {"", None}
        ]
        if not valid_rows:
            continue

        valid_rows.sort(key=lambda row: _float_value(row, "anormly_ratio"))
        best_pos, best_row = max(
            enumerate(valid_rows),
            key=lambda pair: _float_value(pair[1], "pa_f_score"),
        )

        left = max(0, best_pos - 1)
        right = min(len(valid_rows), best_pos + 2)
        neighbors = valid_rows[left:right]
        neighbor_pa = [_float_value(row, "pa_f_score") for row in neighbors]
        neighbor_raw = [_float_value(row, "raw_f_score") for row in neighbors]
        sorted_pa = sorted(
            [_float_value(row, "pa_f_score") for row in valid_rows],
            reverse=True,
        )

        best_pa = _float_value(best_row, "pa_f_score")
        neighbor_min = min(neighbor_pa)
        neighbor_mean = sum(neighbor_pa) / len(neighbor_pa)
        top3_mean = sum(sorted_pa[:3]) / min(3, len(sorted_pa))

        ranked.append(
            {
                "run_index": run_index,
                "robust_rank_key": neighbor_min,
                "pa_neighbor_min": neighbor_min,
                "pa_neighbor_mean": neighbor_mean,
                "pa_top3_mean": top3_mean,
                "pa_best": best_pa,
                "pa_best_minus_neighbor_min": best_pa - neighbor_min,
                "best_anormly_ratio": _float_value(best_row, "anormly_ratio"),
                "raw_at_best_pa": _float_value(best_row, "raw_f_score"),
                "raw_neighbor_mean": sum(neighbor_raw) / len(neighbor_raw),
                "grid_win_size": best_row.get("grid_win_size"),
                "grid_ap_loss_weight": best_row.get("grid_ap_loss_weight"),
                "grid_prototype_k": best_row.get("grid_prototype_k"),
                "grid_prototype_top_k": best_row.get("grid_prototype_top_k"),
                "grid_prototype_weight_mode": best_row.get("grid_prototype_weight_mode"),
                "grid_prototype_weight_temperature": best_row.get("grid_prototype_weight_temperature"),
                "grid_flatten_conv_channels": best_row.get("grid_flatten_conv_channels"),
                "grid_batch_size": best_row.get("grid_batch_size"),
                "checkpoint_path": best_row.get("checkpoint_path"),
                "result_csv": best_row.get("result_csv"),
            }
        )

    ranked.sort(
        key=lambda row: (
            row["pa_neighbor_min"],
            row["pa_neighbor_mean"],
            row["pa_top3_mean"],
            row["pa_best"],
        ),
        reverse=True,
    )

    out_path = robust_summary_path(dataset)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_index",
        "robust_rank_key",
        "pa_neighbor_min",
        "pa_neighbor_mean",
        "pa_top3_mean",
        "pa_best",
        "pa_best_minus_neighbor_min",
        "best_anormly_ratio",
        "raw_at_best_pa",
        "raw_neighbor_mean",
        "grid_win_size",
        "grid_ap_loss_weight",
        "grid_prototype_k",
        "grid_prototype_top_k",
        "grid_prototype_weight_mode",
        "grid_prototype_weight_temperature",
        "grid_flatten_conv_channels",
        "grid_batch_size",
        "checkpoint_path",
        "result_csv",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ranked)
    print(f"[RobustSummary] wrote {out_path}")


def run_command(title, command, dry_run, capture=False):
    print(title)
    print(" ".join(command))
    if dry_run:
        return 0
    try:
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            text=True,
            capture_output=capture,
        )
    except OSError as exc:
        print(f"FAILED TO START: {title}")
        print(exc)
        return 1
    if result.returncode != 0:
        print(f"FAILED: {title}")
        if capture and result.stderr:
            print(result.stderr)
    return result.returncode


def test_one(position, item, dry_run, total, resume_tests=False):
    index, dataset, win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature = item
    ckpt = checkpoint_path(index, dataset)
    if not dry_run and not ckpt.exists():
        print(f"MISSING CHECKPOINT: {ckpt}")
        return item, 1

    csv_path = result_csv_path(index, dataset)
    if resume_tests and not dry_run and csv_path.exists() and not result_csv_complete(index, dataset):
        print(f"REMOVING INCOMPLETE RESULT CSV: {csv_path}")
        csv_path.unlink()

    command = build_test_command(*item)
    title = (
        f"[test {position:03d}/{total:03d}] #{index:05d} {dataset} "
        f"win={win_size} ap={ap_loss_weight} k={prototype_k} ch={channels} "
        f"mode={weight_mode} temp={weight_temperature}"
    )
    return item, run_command(title, command, dry_run, capture=CAPTURE_TEST_OUTPUT)


def run_tests(items, dry_run, workers, resume_tests=False):
    if resume_tests and not dry_run:
        before = len(items)
        items = [item for item in items if not result_csv_complete(item[0], item[1])]
        print(f"resume tests: skipped {before - len(items)} complete checkpoints, pending {len(items)}")
    total = len(items)
    if total == 0:
        return
    if workers <= 1 or dry_run:
        for position, item in enumerate(items, start=1):
            item, returncode = test_one(position, item, dry_run, total, resume_tests=resume_tests)
            if not dry_run and returncode == 0:
                append_summary(item)
        return

    print(f"test workers: {workers}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(test_one, position, item, dry_run, total, resume_tests)
            for position, item in enumerate(items, start=1)
        ]
        for future in as_completed(futures):
            item, returncode = future.result()
            if returncode == 0:
                append_summary(item)


def grid_items(max_runs=None):
    index = 0
    emitted = 0
    for dataset in DATASETS:
        items = []
        for win_size in WIN_SIZES:
            for ap_loss_weight in AP_LOSS_WEIGHTS:
                for prototype_k in PROTOTYPE_K_VALUES:
                    for channels in FLATTEN_CONV_CHANNELS:
                        for weight_mode, weight_temperature in PROTOTYPE_WEIGHT_SETTINGS:
                            if max_runs is not None and emitted >= max_runs:
                                break
                            items.append(
                                (
                                    index,
                                    dataset,
                                    win_size,
                                    ap_loss_weight,
                                    prototype_k,
                                    channels,
                                    weight_mode,
                                    weight_temperature,
                                )
                            )
                            emitted += 1
                            index += 1
                        if max_runs is not None and emitted >= max_runs:
                            break
                    if max_runs is not None and emitted >= max_runs:
                        break
                    if max_runs is not None and emitted >= max_runs:
                        break
                if max_runs is not None and emitted >= max_runs:
                    break
            if max_runs is not None and emitted >= max_runs:
                break
        yield dataset, items
        if max_runs is not None and emitted >= max_runs:
            return


def run_grid(stage="all", dry_run=False, max_runs=None, test_workers=3, resume_tests=False):
    for dataset, items in grid_items(max_runs=max_runs):
        if stage == "rank":
            print(f"\n===== rank {dataset} =====")
            if dry_run:
                print(robust_summary_path(dataset))
                continue
            write_robust_summary(dataset)
            continue

        if stage == "summarize":
            print(f"\n===== summarize {dataset}: {len(items)} runs =====")
            if dry_run:
                print(summary_path(dataset))
                continue
            path = summary_path(dataset)
            if path.exists():
                path.unlink()
            for item in items:
                append_summary(item)
            write_robust_summary(dataset)
            continue

        if stage in {"train", "all"}:
            print(f"\n===== train {dataset}: {len(items)} runs =====")
            for position, item in enumerate(items, start=1):
                index, _, win_size, ap_loss_weight, prototype_k, channels, weight_mode, weight_temperature = item
                if not dry_run and checkpoint_path(index, dataset).exists():
                    print(f"[train {position:03d}/{len(items):03d}] #{index:05d} skip existing checkpoint")
                    continue
                command = build_train_command(*item)
                title = (
                    f"[train {position:03d}/{len(items):03d}] #{index:05d} {dataset} "
                    f"win={win_size} ap={ap_loss_weight} k={prototype_k} "
                    f"ch={channels} mode={weight_mode} temp={weight_temperature}"
                )
                run_command(title, command, dry_run)

        if stage in {"test", "all"}:
            print(f"\n===== test {dataset}: {len(items)} checkpoints =====")
            run_tests(items, dry_run, test_workers, resume_tests=resume_tests)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["train", "test", "all", "summarize", "rank"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--test-workers", type=int, default=3)
    parser.add_argument("--resume-tests", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    total = (
        len(DATASETS)
        * len(WIN_SIZES)
        * len(AP_LOSS_WEIGHTS)
        * len(PROTOTYPE_K_VALUES)
        * len(FLATTEN_CONV_CHANNELS)
        * len(PROTOTYPE_WEIGHT_SETTINGS)
    )
    print(f"total runs: {total}")
    print(f"threshold sweep: {threshold_text()}")
    run_grid(
        stage=args.stage,
        dry_run=args.dry_run,
        max_runs=args.max_runs,
        test_workers=max(1, int(args.test_workers)),
        resume_tests=bool(args.resume_tests),
    )
