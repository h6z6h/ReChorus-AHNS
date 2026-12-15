"""Run the unmodified ReChorus baselines and collect the final dev/test scores."""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from prepare_ml1m import DATA, ROOT, verify


GROCERY = "Grocery_and_Gourmet_Food"
MODELS = ("BPRMF", "NeuMF")
METRICS = ("HR@5", "NDCG@5", "HR@10", "NDCG@10")
COMMON = [
    "--emb_size", "64", "--lr", "1e-3", "--l2", "1e-6", "--batch_size", "256",
    "--early_stop", "10", "--optimizer", "Adam", "--random_seed", "2024",
    "--num_neg", "1", "--num_workers", "0",
    "--test_all", "0", "--metric", "NDCG,HR", "--topk", "5,10", "--main_metric", "NDCG@10",
    "--regenerate", "1", "--save_final_results", "0",
]


def summarize(log, dataset, model):
    text = log.read_text(encoding="utf-8")
    times = re.findall(r"Epoch\s+\d+\s+loss=[\d.]+\s+\[([\d.]+) s\]", text)
    best = re.search(r"Best Iter\(dev\)=\s*(\d+)", text)
    if (not times or not best or "Loss is Nan" in text or "Early stop manually" in text
            or "END:" not in text or not 1 <= int(best[1]) <= len(times)):
        raise RuntimeError(f"Incomplete training, see {log}")
    for phase in ("Dev", "Test"):
        match = re.search(phase + r"\s+After Training: \(([^)]+)\)", text)
        if not match:
            raise RuntimeError(f"Missing {phase} results in {log}")
        scores = dict(pair.split(":") for pair in match[1].split(","))
        if not all(0 <= float(scores[k]) <= 1 for k in METRICS):
            raise ValueError(f"Invalid scores in {log}")
        yield [dataset, model, len(times), best[1], round(mean(map(float, times)), 2),
               phase.lower(), *(scores[k] for k in METRICS)]


def run(args):
    source = ROOT / "data" / args.dataset
    if source == DATA:
        verify(source)
    out = ROOT / "runs" / args.dataset / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    print(f"Results: {out}", flush=True)
    env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
    metadata = {
        "python": platform.python_version(),
        "system": platform.system(),
        "packages": {p: version(p) for p in ("torch", "numpy", "pandas", "scipy", "scikit-learn")},
        "threads": {k: env[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "data_sha256_lf": {},
    }
    with TemporaryDirectory(dir=out) as tmp, (out / "metrics.csv").open(
            "w", encoding="utf-8", newline="") as file:
        # BaseReader writes a pickle beside the CSVs. Keep both source datasets untouched.
        work = Path(tmp) / args.dataset
        work.mkdir()
        for name in ("train.csv", "dev.csv", "test.csv"):
            shutil.copyfile(source / name, work / name)
            # Git may have converted LF to CRLF in a Windows checkout of Grocery.
            raw = (work / name).read_bytes().replace(b"\r\n", b"\n")
            metadata["data_sha256_lf"][name] = hashlib.sha256(raw).hexdigest()
        writer = csv.writer(file)
        writer.writerow(["dataset", "model", "epochs", "best_epoch", "mean_train_seconds",
                         "split", *METRICS])
        for model in args.models:
            log = out / f"{model}.log"
            options = ["--model_name", model, "--dataset", args.dataset,
                       "--epoch", str(args.epochs), *COMMON]
            config = dict(metadata, arguments=dict(zip(options[::2], options[1::2])))
            (out / f"{model}.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            # Relative paths keep user-specific directories out of shareable training logs.
            cmd = [sys.executable, "-B", "main.py", *options,
                   "--path", os.path.relpath(tmp, ROOT / "src"),
                   "--log_file", os.path.relpath(log, ROOT / "src"),
                   "--model_path", os.path.relpath(out / f"{model}.pt", ROOT / "src")]
            subprocess.run(cmd, cwd=ROOT / "src", env=env, check=True)
            writer.writerows(summarize(log, args.dataset, model))
            file.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(DATA.name, GROCERY), default=DATA.name)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--epochs", type=int, default=200, help="200 for full runs, 1 for smoke test")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.models)) != len(args.models):
        parser.error("Specify positive epochs and unique model names")
    run(args)
