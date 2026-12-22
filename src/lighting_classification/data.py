from pathlib import Path

import albumentations as A
import cv2
import pandas as pd
from torch.utils.data import Dataset


CLASSES = ("dark", "normal", "bright")

CLASS_TO_IDX = {
    label: idx for idx, label in enumerate(CLASSES)
}

IDX_TO_CLASS = dict(enumerate(CLASSES))


class LightingDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        root: Path,
        transform: A.Compose | None = None,
    ):
        self.paths = [root / path for path in df["filepath"]]
        self.targets = [CLASS_TO_IDX[label] for label in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        image = cv2.imread(str(self.paths[idx]))

        if image is None:
            raise ValueError(f"Cannot read image: {self.paths[idx]}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image=image)["image"]

        return image, self.targets[idx]
