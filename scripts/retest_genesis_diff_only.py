import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PYTHON = Path(r"D:\ProgramData\anaconda3\envs\fukan\python.exe")
ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "main.py"
SOURCE_ROOT = ROOT / "result" / "grid_test_genesis_temp_sweep_b256"
SOURCE_ROBUST = SOURCE_ROOT / "GENESIS_robust_summary.csv"
OUT_ROOT = ROOT / "result" / "grid_test_genesis_temp_sweep_b256_retest_diff_only"
DATASET_ARG = "GENESIS"
DATASET_DIR = "Genesis"
THRESHOLD_SWEEP = [
    0.900,
    0.930,
    0.950,
    0.960,
    0.970,
    0.980,
    0.990,
    0.995,
    0.996,
    0.997,
    0.998,
    0.999,
]


def threshold_text():
    return ",".join(f"{value:.3f}" for value in THRESHOLD_SWEEP)


def load_items(max_runs=None):
    with open(SOURCE_ROBUST, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    items = []
    for row in rows:
        checkpoint_path = Path(row["checkpoint_path"])
        items.append(
            {
                "run_index": row["run_index"],
                "checkpoint_path": checkpoint_path,
                "win_size": row["grid_win_size"],
                "ap_loss_weight": row["grid_ap_loss_weight"],
                "prototype_k": row["grid_prototype_k"],
                "prototype_top_k": row["grid_prototype_top_k"],
                "prototype_weight_mode": row["grid_prototype_weight_mode"],
                "prototype_weight_temperature": row["grid_prototype_weight_temperature"],
                "flatten_conv_channels": row["grid_flatten_conv_channels"],
                "batch_size": row["grid_batch_size"],
            }
        )
        if max_runs is not None and len(items) >= max_runs:
            break
    return items


def run_dir(item):
    return OUT_ROOT / "runs" / f"{item['run_index']}_{DATASET_ARG}" / "test"


def result_csv_path(item):
    return run_dir(item) / DATASET_DIR / f"{DATASET_DIR}.csv"


def result_csv_complete(item):
    csv_path = result_csv_path(item)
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


def build_test_command(item):
    ckpt = item["checkpoint_path"]
    sweep = threshold_text()
    return [
        str(PYTHON),
        str(MAIN),
        "--mode",
        "test",
        "--dataset",
        DATASET_ARG,
        "--result_root",
        str(run_dir(item)),
        "--model_save_path",
        str(ckpt.parent),
        "--checkpoint_name",
        ckpt.name,
        "--threshold_sweep",
        sweep,
        "--anormly_ratio",
        sweep.split(",")[-1],
        "--win_size",
        str(item["win_size"]),
        "--batch_size",
        str(item["batch_size"]),
        "--ap_loss_weight",
        str(item["ap_loss_weight"]),
        "--prototype_k",
        str(item["prototype_k"]),
        "--prototype_top_k",
        str(item["prototype_top_k"]),
        "--prototype_weight_mode",
        str(item["prototype_weight_mode"]),
        "--prototype_weight_temperature",
        str(item["prototype_weight_temperature"]),
        "--flatten_conv_channels",
        str(item["flatten_conv_channels"]),
    ]


def run_one(position, total, item, resume=False, dry_run=False):
    title = (
        f"[test {position:03d}/{total:03d}] #{item['run_index']} "
        f"win={item['win_size']} ap={item['ap_loss_weight']} "
        f"k={item['prototype_k']} ch={item['flatten_conv_channels']} "
        f"mode={item['prototype_weight_mode']} temp={item['prototype_weight_temperature']}"
    )
    print(title, flush=True)
    if not item["checkpoint_path"].exists():
        print(f"MISSING CHECKPOINT: {item['checkpoint_path']}", flush=True)
        return item, 1
    if resume and result_csv_complete(item):
        print(f"skip complete: {result_csv_path(item)}", flush=True)
        return item, 0
    if result_csv_path(item).exists() and not result_csv_complete(item):
        result_csv_path(item).unlink()

    command = build_test_command(item)
    print(" ".join(command), flush=True)
    if dry_run:
        return item, 0

    log_path = run_dir(item) / "test.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            result = subprocess.run(
                command,
                cwd=str(ROOT),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
    except OSError as exc:
        print(f"FAILED TO START: {title}\n{exc}", flush=True)
        return item, 1
    if result.returncode != 0:
        print(f"FAILED: {title}; see {log_path}", flush=True)
    return item, result.returncode


def _float_value(row, key, default=0.0):
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def summary_path():
    return OUT_ROOT / "GENESIS_summary.csv"


def robust_summary_path():
    return OUT_ROOT / "GENESIS_robust_summary.csv"


def rebuild_summary(items):
    out_path = summary_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    wrote_header = False
    complete = 0
    for item in items:
        csv_path = result_csv_path(item)
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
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
        with open(out_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            if not wrote_header:
                writer.writeheader()
                wrote_header = True
            for row in rows:
                row.update(
                    {
                        "run_index": item["run_index"],
                        "checkpoint_path": str(item["checkpoint_path"]),
                        "result_csv": str(csv_path),
                        "grid_win_size": item["win_size"],
                        "grid_ap_loss_weight": item["ap_loss_weight"],
                        "grid_prototype_k": item["prototype_k"],
                        "grid_prototype_top_k": item["prototype_top_k"],
                        "grid_prototype_weight_mode": item["prototype_weight_mode"],
                        "grid_prototype_weight_temperature": item["prototype_weight_temperature"],
                        "grid_flatten_conv_channels": item["flatten_conv_channels"],
                        "grid_batch_size": item["batch_size"],
                    }
                )
                writer.writerow(row)
        if result_csv_complete(item):
            complete += 1
    print(f"[Summary] complete result CSVs: {complete}/{len(items)}")
    if wrote_header:
        print(f"[Summary] wrote {out_path}")


def write_robust_summary():
    path = summary_path()
    if not path.exists():
        print(f"MISSING SUMMARY CSV: {path}")
        return
    with open(path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    grouped = {}
    for row in rows:
        grouped.setdefault(row.get("run_index", ""), []).append(row)

    ranked = []
    for run_index, run_rows in grouped.items():
        valid_rows = [row for row in run_rows if row.get("pa_f_score", "") not in {"", None}]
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
    out_path = robust_summary_path()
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


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rank-only", action="store_true")
    args = parser.parse_args(argv)

    items = load_items(max_runs=args.max_runs)
    print(f"source: {SOURCE_ROBUST}")
    print(f"output: {OUT_ROOT}")
    print(f"total checkpoints: {len(items)}")
    print(f"threshold sweep: {threshold_text()}")

    if not args.rank_only:
        workers = max(1, int(args.workers))
        if workers == 1 or args.dry_run:
            for position, item in enumerate(items, start=1):
                run_one(position, len(items), item, resume=args.resume, dry_run=args.dry_run)
        else:
            print(f"test workers: {workers}")
            with ThreadPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(
                        run_one,
                        position,
                        len(items),
                        item,
                        args.resume,
                        args.dry_run,
                    )
                    for position, item in enumerate(items, start=1)
                ]
                for future in as_completed(futures):
                    future.result()

    if not args.dry_run:
        rebuild_summary(items)
        write_robust_summary()


if __name__ == "__main__":
    main(sys.argv[1:])
