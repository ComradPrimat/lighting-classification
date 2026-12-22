"""Call inside mlflow.start_run()."""
import json
import subprocess

import albumentations as A
import mlflow
import mlflow.pytorch
import numpy as np
from mlflow.data.dataset_source_registry import get_dataset_source_from_json

from .data import CLASSES


def log_source(root, notebook):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    mlflow.set_tags({
        "mlflow.source.name": str(notebook),
        "mlflow.source.type": "NOTEBOOK",
        "mlflow.source.git.commit": git("rev-parse", "HEAD"),
        "mlflow.source.git.branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "mlflow.source.git.dirty": str(bool(git("status", "--porcelain"))).lower(),
    })


def log_dataset(frame, path, context):
    source = get_dataset_source_from_json(
        json.dumps({"uri": path.resolve().as_uri()}), source_type="local"
    )
    dataset = mlflow.data.from_pandas(
        frame.astype({"label": str, "cluster": str}),
        name=f"lighting-{path.stem}",
        targets="label",
        source=source,
    )
    mlflow.log_input(dataset, context=context)
    return dataset


def log_inputs(root, frames, params, transforms, *, source="notebooks/05_resnet18_scratch.ipynb"):
    log_source(root, source)
    mlflow.log_params(params)
    for split, transform in transforms.items():
        mlflow.log_dict(A.to_dict(transform), f"transforms/{split}.json")

    data = root / "data/processed"
    log_dataset(frames["train"], data / "train.parquet", "training")
    return log_dataset(frames["val"], data / "val.parquet", "validation")


def log_best(model, history, best_epoch, validation, val, stats):
    best = history.set_index("epoch").loc[best_epoch]
    mlflow.log_params({
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    })
    info = mlflow.pytorch.log_model(
        model.eval(),
        name=mlflow.active_run().info.run_name,
        input_example=np.stack([val[i][0].numpy() for i in range(2)]),
        serialization_format="pt2",
        step=best_epoch,
        metadata={"classes": list(CLASSES), "normalization": stats},
    )
    scores = {f"best_{k}": float(v) for k, v in best.items() if k.startswith("val_")}
    mlflow.log_metrics(scores, step=best_epoch, model_id=info.model_id, dataset=validation)
    mlflow.log_metric("best_epoch", best_epoch)
    return info.model_uri
