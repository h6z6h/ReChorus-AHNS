"""Validate four formal ReChorus runs and export their results and learning curves."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from run_baselines import COMMON, DATA, GROCERY, METRICS, MODELS, ROOT, summarize, verify


EPOCH = re.compile(
    r"Epoch\s+(\d+)\s+loss=([\d.]+)\s+\[([\d.]+) s\]\s+"
    r"dev=\(HR@10:([\d.]+),NDCG@10:([\d.]+)\)"
)
DATASETS = (DATA.name, GROCERY)


def check_run(config_file, dataset, model):
    """Read the full log, excluding the untrained test and per-epoch validation lines."""
    config = json.loads(config_file.read_text(encoding="utf-8"))
    expected = dict(zip(COMMON[::2], COMMON[1::2]))
    expected.update({"--epoch": "200", "--dataset": dataset, "--model_name": model})
    if config["arguments"] != expected:
        raise ValueError(f"Formal parameters do not match: {config_file}")
    for name in ("train.csv", "dev.csv", "test.csv"):
        raw = (ROOT / "data" / dataset / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != config["data_sha256_lf"][name]:
            raise ValueError(f"Different {name} in {config_file}")

    log = config_file.with_suffix(".log")
    text = log.read_text(encoding="utf-8")
    rows = list(summarize(log, dataset, model))
    epochs = EPOCH.findall(text)
    count, best = rows[0][2], int(rows[0][3])
    if [int(e[0]) for e in epochs] != list(range(1, count + 1)):
        raise ValueError(f"Missing or duplicated epochs in {log}")
    if count != 200 and f"Early stop at {count} based on dev result." not in text:
        raise ValueError(f"Unexpected end of training in {log}")
    if not config_file.with_suffix(".pt").stat().st_size or "Load model from" not in text:
        raise ValueError(f"Missing checkpoint or reload in {log}")
    # ReChorus prints four decimals. Use its best index, as rounded scores can tie.
    if (float(epochs[best - 1][-1]) != max(float(e[-1]) for e in epochs)
            or rows[0][-1] != epochs[best - 1][-1]):
        raise ValueError(f"Best epoch and final validation score disagree in {log}")
    with config_file.with_name("metrics.csv").open(encoding="utf-8", newline="") as file:
        saved = [r for r in csv.reader(file) if r[:2] == [dataset, model]]
    if saved != [list(map(str, row)) for row in rows]:
        raise ValueError(f"Saved metrics differ from {log}")
    return rows, [[dataset, model, *e] for e in epochs]


def collect(dirs, output):
    verify(DATA)
    results, curves = [], []
    for dataset in DATASETS:
        for model in MODELS:
            files = [d / f"{model}.json" for d in dirs if d.parent.name == dataset
                     and (d / f"{model}.json").is_file()]
            if len(files) != 1:
                raise ValueError(f"Expected one run for {dataset}/{model}, found {len(files)}")
            rows, epochs = check_run(files[0], dataset, model)
            results.extend(rows)
            curves.extend(epochs)
    output.mkdir(parents=True, exist_ok=True)
    for name, header, rows in (
        ("baseline_results.csv", ["epochs", "best_epoch", "mean_train_seconds", "split", *METRICS], results),
        ("baseline_epochs.csv", ["epoch", "loss", "train_seconds", "dev_HR@10", "dev_NDCG@10"], curves),
    ):
        with (output / name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["dataset", "model", *header])
            writer.writerows(rows)
        print(f"{output / name}: {len(rows)} rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dirs", type=Path, nargs="+", help="Explicit runs/<dataset>/<timestamp> folders")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "summary")
    args = parser.parse_args()
    collect(args.dirs, args.output)
