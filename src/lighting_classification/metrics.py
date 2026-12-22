"""Epoch metrics. Class indices encode dark < normal < bright."""
from torchmetrics import MeanAbsoluteError, MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall,
)

from .data import CLASSES


def make_metrics(device):
    n = len(CLASSES)
    return MetricCollection({
        "accuracy": MulticlassAccuracy(num_classes=n, average="micro"),
        "macro_precision": MulticlassPrecision(num_classes=n, average="macro"),
        "macro_recall": MulticlassRecall(num_classes=n, average="macro"),
        "macro_f1": MulticlassF1Score(num_classes=n, average="macro"),
        "mae": MeanAbsoluteError(),
    }, compute_groups=False).to(device)
