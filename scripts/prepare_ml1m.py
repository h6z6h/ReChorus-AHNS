"""Build the group's per-user MovieLens-1M Top-K split for ReChorus."""
import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ML_1M_LOO"
CHECKSUMS = Path(__file__).with_name("ml1m.sha256")
URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ZIP_SHA256 = "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20"
NEGATIVES = 99


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(directory):
    for line in CHECKSUMS.read_text(encoding="ascii").splitlines():
        expected, name = line.split()
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing {directory / name}. Run python scripts/prepare_ml1m.py")
        if digest(directory / name) != expected:
            raise ValueError(f"SHA-256 mismatch: {directory / name}")
    print(f"Verified {directory} against {CHECKSUMS.name}")


def read_source(archive):
    if not archive.exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != ZIP_SHA256:
            raise ValueError("Unexpected MovieLens archive, download aborted")
        archive.write_bytes(data)
    if digest(archive) != ZIP_SHA256:
        raise ValueError(f"Check the original GroupLens archive: {archive}")
    with zipfile.ZipFile(archive) as raw:
        ratings = pd.read_csv(io.BytesIO(raw.read("ml-1m/ratings.dat").replace(b"::", b",")),
                              names=["user_id", "item_id", "rating", "time"])
        movies = pd.read_csv(raw.open("ml-1m/movies.dat"), sep="::", engine="python",
                             encoding="latin-1", names=["item_id", "title", "genre"])
    return ratings, movies


def positive_core(ratings):
    positives = ratings.loc[ratings.rating >= 4, ["user_id", "item_id", "time"]].copy()
    while True:
        keep = ((positives.groupby("user_id").item_id.transform("size") >= 5) &
                (positives.groupby("item_id").user_id.transform("size") >= 5))
        if keep.all():
            return positives
        positives = positives.loc[keep].copy()


def sample_negatives(users, rated, n_items, seed):
    # Exclude all rated movies, including low ratings and both held-out positives.
    rng = np.random.RandomState(seed)
    result = []
    for uid in users:
        available = np.ones(n_items + 1, dtype=bool)
        available[0] = False
        available[rated[uid]] = False
        result.append(rng.choice(np.flatnonzero(available), NEGATIVES, replace=False).tolist())
    return result


def prepare(archive, directory):
    ratings, movies = read_source(archive)
    positives = positive_core(ratings)
    if positives.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Unexpected repeated user/movie pair")
    directory.mkdir(parents=True, exist_ok=True)
    maps = {}
    for key, filename in (("user_id", "user2newid.json"), ("item_id", "item2newid.json")):
        ids = sorted(positives[key].unique().tolist())
        maps[key] = {original: i for i, original in enumerate(ids, 1)}
        positives[key] = positives[key].map(maps[key])
        (directory / filename).write_bytes((json.dumps(maps[key]) + "\n").encode("ascii"))

    # Stable order keeps the ratings.dat row order for timestamps tied to the second.
    positives.sort_values("time", kind="stable", inplace=True)
    offset = positives.groupby("user_id").cumcount(ascending=False)
    train = positives.loc[offset >= 2]
    n_items = len(maps["item_id"])
    if train.item_id.nunique() != n_items:
        raise ValueError("Held-out item absent from training")
    train.to_csv(directory / "train.csv", index=False, sep="\t", lineterminator="\n")

    rated = ratings[["user_id", "item_id"]].copy()
    for key in maps:
        rated[key] = rated[key].map(maps[key])
    rated = rated.dropna().astype(int).groupby("user_id").item_id.apply(list).to_dict()
    for phase, position, seed in (("dev", 1, 1), ("test", 0, 2)):
        split = positives.loc[offset == position].copy()
        split["neg_items"] = sample_negatives(split.user_id, rated, n_items, seed)
        split.to_csv(directory / f"{phase}.csv", index=False, sep="\t", lineterminator="\n")

    meta = movies.loc[movies.item_id.isin(maps["item_id"])].copy()
    meta["item_id"] = meta.item_id.map(maps["item_id"])
    if meta.item_id.nunique() != n_items:
        raise ValueError("Missing movie metadata")
    for key in ("genre", "title"):
        meta[f"i_{key}_c"] = pd.factorize(meta[key], sort=True)[0] + 1
    meta[["item_id", "i_genre_c", "i_title_c"]].to_csv(
        directory / "item_meta.csv", index=False, sep="\t", lineterminator="\n")
    print(f"users={len(rated)}, items={n_items}, positives={len(positives)}, "
          f"train={len(train)}, dev={len(rated)}, test={len(rated)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT.parent / "ml-1m.zip",
                        help="GroupLens archive (default: ../ml-1m.zip). Download if absent.")
    parser.add_argument("--output", type=Path, default=DATA, help="Default: data/ML_1M_LOO")
    parser.add_argument("--verify-only", action="store_true", help="Check all six files offline.")
    args = parser.parse_args()
    if not args.verify_only:
        prepare(args.archive, args.output)
    verify(args.output)
