import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

from lighting_classification.utils import seed_all, print_device_info


def extract_embeddings(
    paths: list[str],
    model: str,
    batch_size: int,
    num_workers: int,
) -> np.ndarray:
    cuda = torch.cuda.is_available()
    bf16 = cuda and torch.cuda.is_bf16_supported()

    pipe = pipeline(
        "image-feature-extraction",
        model=model,
        device=0 if cuda else -1,
        dtype=torch.bfloat16 if bf16 else torch.float32,
    )

    features = pipe(
        paths,
        batch_size=batch_size,
        num_workers=num_workers,
        pool=True,
    )

    X = np.asarray(features, dtype=np.float32).reshape(len(paths), -1)

    if X.shape[1] != pipe.model.config.hidden_size:
        raise ValueError(f"Unexpected embedding shape: {X.shape}")

    if not np.isfinite(X).all():
        raise ValueError("Embeddings contain non-finite values")

    return X


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="facebook/dinov2-giant")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_all(args.seed)
    print_device_info()

    print(f"Model: {args.model}")
    print(f"Batch size: {args.batch_size}")
    print(f"Workers: {args.num_workers}")
    print(f"Seed: {args.seed}")

    seed_all(args.seed)

    df = pd.read_parquet(args.manifest)

    X = extract_embeddings(
        paths=df["filepath"].tolist(),
        model=args.model,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        args.output,
        embeddings=X,
        ids=df["id"].to_numpy(dtype=str),
        paths=df["filepath"].to_numpy(dtype=str),
        labels=df["label"].to_numpy(dtype=str),
        model=args.model,
        seed=args.seed,
    )

    print(f"Saved embeddings {X.shape} to {args.output}")


if __name__ == "__main__":
    main()
