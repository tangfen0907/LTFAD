import argparse
import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "main.py"

DATASETS = ["Genesis"]

# Coarse Genesis sensitivity grid.  Keep the values broad rather than fine so
# the sweep covers the main regimes without exploding into tiny increments.
WIN_SIZES = [10, 20, 50]
DILATIONS = [1, 3, 6]
DENSE_CHANNELS = [64]
DILATED_CHANNELS = [64]
MASK_RATIOS = [0.0, 0.05, 0.2 ]
AGREEMENT_WEIGHTS = [0.0, 0.1, 0.5, 1.0]
VARIABLE_SCORE_REDUCTIONS = ["max", "top3_mean"]
NUM_REDUCTIONS = len(VARIABLE_SCORE_REDUCTIONS)
PRED_LENS = [1, 3, 5]
BATCH_SIZE = 256
ANORMLY_RATIOS = [0.90, 0.950, 0.97, 0.990, 0.995, 0.999]


def threshold_text():
    return ",".join(f"{value:.3f}" for value in ANORMLY_RATIOS)


def data_path_for(dataset):
    if dataset.upper() == "WADI":
        return "WaDi"
    if dataset.upper() == "GENESIS":
        return "Genesis"
    if dataset.upper() == "SWAT":
        return "SWAT"
    return dataset


def checkpoint_name(index, dataset):
     # variable_score_reduction doesn't affect model weights, so reuse base checkpoint
     base = index // NUM_REDUCTIONS
     return f"grid_rfpd_{dataset}_{base:05d}.pt"


def checkpoint_path(result_root, index, dataset):
    return result_root / data_path_for(dataset) / "checkpoints" / checkpoint_name(index, dataset)


def model_args(item):
    (
        _,
        _,
        win_size,
        dilation_t,
        dense_channels,
        dilated_channels,
        mask_ratio,
        agreement_weight,
        pred_len,
         variable_score_reduction,
    ) = item
    return [
        "--win_size",
        str(win_size),
        "--pred_len",
        str(pred_len),
        "--batch_size",
        str(BATCH_SIZE),
        "--dense_channels",
        str(dense_channels),
        "--dilated_channels",
        str(dilated_channels),
        "--dilation_t",
        str(dilation_t),
        "--mask_ratio",
        str(mask_ratio),
        "--agreement_weight",
        str(agreement_weight),
        "--horizon_score_reduction",
        "mean",
        "--variable_score_reduction",
         variable_score_reduction,
    ]


def build_train_command(python, result_root, item):
    index, dataset, *_ = item
    return [
        str(python),
        str(MAIN),
        "--dataset",
        dataset,
        "--result_root",
        str(result_root),
        "--checkpoint_name",
        checkpoint_name(index, dataset),
        "--train_only",
        "true",
    ] + model_args(item)


def build_test_command(python, result_root, item):
    index, dataset, *_ = item
    sweep = threshold_text()
    ckpt = checkpoint_path(result_root, index, dataset)
    return [
        str(python),
        str(MAIN),
        "--mode",
        "test",
        "--dataset",
        dataset,
        "--result_root",
        str(result_root),
        "--result_csv_path",
        str(result_root / f"{data_path_for(dataset)}_sensitivity.csv"),
        "--log_to_file",
        "false",
        "--model_save_path",
        str(ckpt.parent),
        "--checkpoint_name",
        ckpt.name,
        "--threshold_sweep",
        sweep,
        "--anormly_ratio",
        sweep.split(",")[-1],
    ] + model_args(item)


def result_csv_path(result_root, index, dataset):
    return result_root / f"{data_path_for(dataset)}_sensitivity.csv"


def result_csv_complete(result_root, index, dataset):
    csv_path = result_csv_path(result_root, index, dataset)
    if not csv_path.exists():
        return False

    expected = {round(value, 3) for value in ANORMLY_RATIOS}
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    except Exception as exc:
        print(f"UNREADABLE RESULT CSV: {csv_path} ({exc})")
        return False

    found = set()
    for row in rows:
        try:
            row_idx = int(row.get("index", -1))
            if row_idx != index:
                continue
            found.add(round(float(row.get("anormly_ratio", "")), 3))
        except (TypeError, ValueError):
            continue
    return expected.issubset(found)


def run_command(title, command, dry_run):
    print(f"\n===== {title} =====")
    print(" ".join(str(part) for part in command))
    if dry_run:
        return 0
    return subprocess.run(command, cwd=str(ROOT)).returncode


def train_one(args, item):
    index, dataset, *_ = item
    ckpt = checkpoint_path(args.result_root, index, dataset)
    if ckpt.exists() and not args.force:
        print(f"SKIP TRAIN existing checkpoint: {ckpt}")
        return item, 0
    title = describe_item("train", item)
    command = build_train_command(args.python, args.result_root, item)
    return item, run_command(title, command, args.dry_run)


def test_one(args, item):
    index, dataset, *_ = item
    if result_csv_complete(args.result_root, index, dataset) and not args.force:
        print(f"SKIP TEST complete CSV: {result_csv_path(args.result_root, index, dataset)}")
        return item, 0
    title = describe_item("test", item)
    command = build_test_command(args.python, args.result_root, item)
    return item, run_command(title, command, args.dry_run)


def describe_item(prefix, item):
    (
        index,
        dataset,
        win_size,
        dilation_t,
        dense_channels,
        dilated_channels,
        mask_ratio,
        agreement_weight,
        pred_len,
         variable_score_reduction,
    ) = item
    return (
        f"{prefix} #{index:05d} {dataset} "
        f"N={win_size} H={pred_len} m={dense_channels} n={dilated_channels} "
        f"dil={dilation_t} mask={mask_ratio} aw={agreement_weight}"
         f" red={variable_score_reduction}"
    )


def build_items(datasets):
    items = []
    index = 0
    for dataset in datasets:
        for win_size in WIN_SIZES:
            for dilation_t in DILATIONS:
                for dense_channels in DENSE_CHANNELS:
                    for dilated_channels in DILATED_CHANNELS:
                        for mask_ratio in MASK_RATIOS:
                            for agreement_weight in AGREEMENT_WEIGHTS:
                                for pred_len in PRED_LENS:
                                     for variable_score_reduction in VARIABLE_SCORE_REDUCTIONS:
                                        item = (
                                            index,
                                            dataset,
                                        win_size,
                                        dilation_t,
                                        dense_channels,
                                        dilated_channels,
                                        mask_ratio,
                                        agreement_weight,
                                            pred_len,
                                             variable_score_reduction,
                                        )
                                        index += 1
                                        items.append(item)
    return items


def run_phase(args, items, worker):
    failed = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_workers))) as executor:
        future_map = {executor.submit(worker, args, item): item for item in items}
        for future in as_completed(future_map):
            item, code = future.result()
            if code != 0:
                failed.append((item, code))
    return failed


def parse_args():
    parser = argparse.ArgumentParser(description="RFPD-AD grid runner.")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--result_root", type=Path, default=ROOT / "result" / "sensitivity_genesis_big_grid")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--max_workers", type=int, default=1)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    items = build_items(args.datasets)
    print(f"RFPD-AD Genesis sensitivity grid items: {len(items)}")
    print(f"anormly_ratio sweep: {threshold_text()}")
    args.result_root.mkdir(parents=True, exist_ok=True)

    failed = []
    if not args.skip_train:
        failed.extend(run_phase(args, items, train_one))
    if not args.skip_test:
        failed.extend(run_phase(args, items, test_one))

    if failed:
        print("\nFailed runs:")
        for item, code in failed:
            print(f"  code={code} {describe_item('run', item)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
