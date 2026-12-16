"""Run a named AHNS experiment set, or verify saved runs and export public metrics."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from run_baselines import DATA, GROCERY, METRICS, ROOT, summarize, verify


PLAN = Path(__file__).with_name("ahns_plan.csv")
SAMPLES = {DATA.name: 562308, GROCERY: 121892}
GROCERY_LF = {
    "train.csv": "75847958fbcfec35dd0a20bda43432c22a5d7e5b5fe571fef0b25ff580b475f4",
    "dev.csv": "39a17a018a883991cce4404a0e9d38bc7f1fda09fb8fafabd3b3e5811fdb9c80",
    "test.csv": "3e0ac1cf6acc4e4a96964e7334a0a2f592097197ad36f25dc6b336154f834aa4",
}
METHODS = {"single": ("1", "uniform"), "uniform": ("3", "uniform"), "softmax": ("3", "softmax")}
CURVE = ("epoch", "train_loss", "mean_positive", "mean_negative", "mean_target",
         "below_eps_count", "clamp_rate", "hardness_valid", "hardness_coverage",
         "mean_hardness", "fit_seconds", *("dev_" + m for m in METRICS))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plan():
    rows = read_csv(PLAN)
    if len({r["tag"] for r in rows}) != len(rows):
        raise ValueError("Duplicate experiment tag")
    for r in rows:
        if (not re.fullmatch(r"[a-z0-9_]+", r["tag"]) or r["dataset"] not in SAMPLES
                or r["method"] not in METHODS):
            raise ValueError(f"Invalid experiment: {r}")
    return rows


def parameters(job, epochs):
    k, weighting = METHODS[job["method"]]
    return {
        "model_name": "AHNS", "dataset": job["dataset"], "random_seed": job["seed"],
        "emb_size": "64", "optimizer": "Adam", "lr": "1e-3", "l2": "1e-6",
        "batch_size": "256", "epoch": str(epochs), "early_stop": "10", "num_workers": "0",
        "test_all": "0", "metric": "NDCG,HR", "topk": "5,10", "main_metric": "NDCG@10",
        "candidate_size": job["candidate_size"], "alpha": job["alpha"], "beta": job["beta"],
        "p": job["p"], "ahns_base": job["ahns_base"], "ahns_eps": "1e-6",
        "ahns_k": k, "ahns_weighting": weighting, "ahns_tau": "0.1",
        "regenerate": "1", "save_final_results": "0",
    }


def check_data(dataset):
    source = ROOT / "data" / dataset
    if dataset == DATA.name:
        verify(source)
    hashes = {}
    for name, expected in GROCERY_LF.items():
        data = (source / name).read_bytes()
        if dataset == GROCERY and hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Grocery checksum mismatch: {name}")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def train(job, epochs, out, scratch, hashes):
    dataset = job["dataset"]
    work = scratch / dataset
    if not work.exists():
        work.mkdir()
        for name in hashes:
            shutil.copyfile(ROOT / "data" / dataset / name, work / name)
    out.mkdir()
    write_csv(out / "data_hashes.csv", [{"File": f, "Hash": h} for f, h in hashes.items()])
    # The cache goes beside the temporary copies. Use relative paths in local logs.
    flags = parameters(job, epochs)
    for key, path in (("path", scratch), ("log_file", out / "run.log"),
                      ("model_path", out / "best.pt"), ("ahns_csv", out / "epochs.csv")):
        flags[key] = os.path.relpath(path, ROOT)
    args = [item for key, value in flags.items() for item in ("--" + key, value)]
    (out / "args.json").write_text(json.dumps(args, indent=2) + "\n", encoding="utf-8")
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    subprocess.run([sys.executable, "-B", "src/main.py", *args], cwd=ROOT, env=env, check=True)


def collect(job, folder, epochs, hashes):
    """Check the exact validation curve against the reloaded checkpoint's logged scores."""
    args = json.loads((folder / "args.json").read_text(encoding="utf-8-sig"))
    actual = dict(zip(args[::2], map(str, args[1::2])))
    # The original single-negative experiments predate the multi-negative flags.
    defaults = {"optimizer": "Adam", "ahns_k": "1", "ahns_weighting": "uniform", "ahns_tau": "0.1"}
    config = parameters(job, epochs)
    for key, value in config.items():
        if actual.get("--" + key, defaults.get(key)) != value:
            raise ValueError(f"Different {key} in {folder}")
    saved = {r["File"]: r["Hash"].lower() for r in read_csv(folder / "data_hashes.csv")}
    if saved != hashes or not (folder / "best.pt").stat().st_size:
        raise ValueError(f"Wrong data or empty checkpoint in {folder}")

    log = folder / "run.log"
    dev, test = summarize(log, job["dataset"], "AHNS")
    text = log.read_text(encoding="utf-8")
    times = re.findall(r"Epoch\s+(\d+)\s+loss=[\d.]+\s+\[([\d.]+) s\]", text)
    rows = read_csv(folder / "epochs.csv")
    n = len(rows)
    if (not 0 < n <= epochs or n != len(times) or "Load model from" not in text
            or (n < epochs and f"Early stop at {n} based on dev" not in text)):
        raise ValueError(f"Incomplete training in {folder}")
    curves = []
    for i, (row, (number, seconds)) in enumerate(zip(rows, times), 1):
        if (int(row["epoch"]) != i or int(number) != i or row["dataset"] != job["dataset"]
                or row["seed"] != job["seed"] or int(row["train_samples"]) != SAMPLES[job["dataset"]]
                or row["ahns_base"] != job["ahns_base"]
                or row.get("ahns_weighting", "uniform") != config["ahns_weighting"]):
            raise ValueError(f"Wrong epoch or method in {folder}, row {i}")
        for key in ("candidate_size", "alpha", "beta", "p", "ahns_eps", "ahns_k", "ahns_tau"):
            if float(row.get(key, defaults.get(key))) != float(config[key]):
                raise ValueError(f"Wrong {key} in {folder}, row {i}")
        for field in CURVE:
            if field == "mean_hardness" and row[field] == "" and row["hardness_valid"] == "0":
                continue
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Non-finite {field} in {folder}, row {i}")
        curves.append({"tag": job["tag"], "train_s": seconds, **{key: row[key] for key in CURVE}})

    scores = [float(row["dev_NDCG@10"]) for row in rows]
    best = max(scores)
    # BaseRunner logs the first maximum but saves again on an exact tie.
    first, last = scores.index(best) + 1, n - scores[::-1].index(best)
    checkpoint = rows[last - 1]
    if first != int(dev[3]) or any(abs(float(checkpoint["dev_" + m]) - float(v)) > 0.000051
                                   for m, v in zip(METRICS, dev[-4:])):
        raise ValueError(f"Best validation scores disagree in {folder}")
    total = sum(float(t) for _, t in times)
    result = dict(job, ahns_k=config["ahns_k"], ahns_tau=config["ahns_tau"], epoch_limit=epochs,
                  first_best=first, saved_epoch=last, epochs=n, dev_NDCG10=best,
                  train_s=round(total, 1), mean_s=round(total / n, 3),
                  hardness=checkpoint["mean_hardness"], coverage=checkpoint["hardness_coverage"])
    result.update({"test_" + m: v for m, v in zip(METRICS, test[-4:])})
    return result, curves


def main():
    jobs = plan()
    suites = sorted({s for j in jobs for s in j["suites"].split()})
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--suite", choices=["all", *suites])
    group.add_argument("--tag", help="One exact tag from scripts/ahns_plan.csv")
    parser.add_argument("--list", action="store_true", help="Print the plan without training")
    parser.add_argument("--epochs", type=int, default=200, help="Use 1 for a smoke test")
    parser.add_argument("--collect-from", type=Path, help="Read existing <tag> folders, no training")
    parser.add_argument("--output", type=Path, help="New directory, default runs/ahns/<timestamp>")
    args = parser.parse_args()
    selected = [j for j in jobs if args.suite == "all" or args.suite in j["suites"].split()
                or j["tag"] == args.tag]
    if not selected or not 1 <= args.epochs <= 200:
        parser.error("Unknown tag or invalid --epochs (1 to 200)")
    if args.list:
        for j in selected:
            print(j["tag"], j["dataset"], j["method"], "seed", j["seed"], "beta", j["beta"])
        return

    hashes = {ds: check_data(ds) for ds in {j["dataset"] for j in selected}}
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S-%f")
    out = (args.output or ROOT / "runs" / "ahns" / stamp).resolve()
    out.mkdir(parents=True, exist_ok=False)
    print("Results:", out, flush=True)
    results, curves = [], []
    with TemporaryDirectory(dir=out) as tmp:
        for job in selected:
            folder = (args.collect_from or out) / job["tag"]
            data = hashes[job["dataset"]]
            if not args.collect_from:
                train(job, args.epochs, folder, Path(tmp), data)
            result, history = collect(job, folder, args.epochs, data)
            results.append(result)
            curves.extend(history)
            print(job["tag"], "best", result["saved_epoch"], "test NDCG@10", result["test_NDCG@10"], flush=True)
    write_csv(out / "ahns_results.csv", results)
    write_csv(out / "ahns_epochs.csv", curves)


if __name__ == "__main__":
    main()
