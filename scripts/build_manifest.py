import argparse
from pathlib import Path

import pandas as pd


LABELS = {
    0: "dark",
    1: "normal",
    2: "bright",
}


def validate_annotations(df: pd.DataFrame) -> None:
    if df.empty:
        raise ValueError("Empty annotations")

    if missing := {"id", "label"} - set(df.columns):
        raise ValueError(f"Missing columns: {missing}")

    if df[["id", "label"]].isna().any(axis=None):
        raise ValueError("Missing values in annotations")

    if not df["id"].is_unique:
        raise ValueError("Duplicate image IDs")

    if not df["label"].isin(LABELS).all():
        raise ValueError("Invalid labels")


def build_manifest(df: pd.DataFrame, images_dir: Path) -> pd.DataFrame:
    df = df[["id", "label"]].copy()

    df["label"] = df["label"].map(LABELS)
    order = pd.CategoricalDtype(categories=list(LABELS.values()), ordered=True)
    df["label"] = df["label"].astype(order)

    df["filepath"] = df.apply(
        lambda row: str(images_dir / row["label"] / f"{row['id']}.png"),
        axis=1,
    )

    return df


def validate_manifest(df: pd.DataFrame) -> None:
    mask = df["filepath"].map(lambda path: Path(path).is_file())

    if not mask.all():
        raise FileNotFoundError(f"Missing images: {(~mask).sum()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.annotations, dtype={"id": "string"})
    validate_annotations(df)

    manifest = build_manifest(df, args.images_dir)
    validate_manifest(manifest)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_parquet(args.output, index=False)

    print(f"Saved {len(manifest)} samples to {args.output}")


if __name__ == "__main__":
    main()
