import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from lighting_classification.utils import seed_all


def compute_clusters(
    X: np.ndarray,
    n_clusters: int,
    seed: int,
) -> np.ndarray:
    X_norm = normalize(X, norm="l2")

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=12,
    )

    return kmeans.fit_predict(X_norm)


def split_dataset(
    df: pd.DataFrame,
    val_size: float,
    test_size: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n_test = round(len(df) * test_size)
    n_val = round(len(df) * val_size)

    stratify = df["label"].astype(str) + "_" + df["cluster"].astype(str)

    train_val, test = train_test_split(
        df,
        test_size=n_test,
        stratify=stratify,
        random_state=seed,
    )

    train, val = train_test_split(
        train_val,
        test_size=n_val,
        stratify=stratify.loc[train_val.index],
        random_state=seed,
    )

    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--n-clusters", type=int, default=10)
    parser.add_argument("--val-size", type=float, default=0.2)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_all(args.seed)

    df = pd.read_parquet(args.manifest).reset_index(drop=True)

    with np.load(args.embeddings) as data:
        X = data["embeddings"]
        ids = data["ids"]

    if not np.array_equal(ids, df["id"].to_numpy(dtype=str)):
        raise ValueError("Manifest and embeddings mismatch")

    df["cluster"] = compute_clusters(
        X=X,
        n_clusters=args.n_clusters,
        seed=args.seed,
    )

    train, val, test = split_dataset(
        df=df,
        val_size=args.val_size,
        test_size=args.test_size,
        seed=args.seed,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name, split in (
        ("train", train),
        ("val", val),
        ("test", test),
    ):
        split.to_parquet(
            args.output_dir / f"{name}.parquet",
            index=False,
        )

        print(f"\n{name}: {len(split)} samples")
        print(pd.crosstab(split["cluster"], split["label"], margins=True))


if __name__ == "__main__":
    main()
