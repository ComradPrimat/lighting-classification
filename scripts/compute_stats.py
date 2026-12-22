import argparse
import json
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd

from tqdm import tqdm

from lighting_classification.data import LightingDataset


def compute_channel_stats(
    dataset: LightingDataset,
) -> tuple[np.ndarray, np.ndarray]:
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq_sum = np.zeros(3, dtype=np.float64)
    n_pixels = 0

    for image, _ in tqdm(dataset, desc="Computing RGB statistics"):
        image = image.astype(np.float64) / 255.0

        channel_sum += image.sum(axis=(0, 1))
        channel_sq_sum += np.square(image).sum(axis=(0, 1))

        n_pixels += image.shape[0] * image.shape[1]

    if n_pixels == 0:
        raise ValueError("Empty dataset")

    mean = channel_sum / n_pixels
    variance = channel_sq_sum / n_pixels - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0))

    if np.any(std == 0):
        raise ValueError("Zero standard deviation")

    return mean, std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()

    df = pd.read_parquet(args.train)

    transform = A.Compose([
        A.Resize(args.image_size, args.image_size),
    ])

    dataset = LightingDataset(
        df=df,
        root=Path("."),
        transform=transform,
    )

    mean, std = compute_channel_stats(dataset)

    stats = {
        "image_size": args.image_size,
        "mean": mean.tolist(),
        "std": std.tolist(),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w") as f:
        json.dump(stats, f, indent=4)

    print(f"MEAN = {tuple(mean.round(6).tolist())}")
    print(f"STD = {tuple(std.round(6).tolist())}")


if __name__ == "__main__":
    main()
