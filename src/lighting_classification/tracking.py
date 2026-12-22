"""MLflow 3 tracking for 05_resnet18_scratch.ipynb. Call inside an active run."""
import hashlib
import json
import platform
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import albumentations as A
import mlflow
import mlflow.pytorch
import numpy as np
import pandas as pd
import torch
import yaml
from mlflow.data.dataset_source_registry import get_dataset_source_from_json

from .data import CLASSES


def _git_tags(root):
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {"git_available": "false"}

    tags = {
        "mlflow.source.git.commit": commit,
        "mlflow.source.git.branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "mlflow.source.git.dirty": str(bool(git("status", "--porcelain"))).lower(),
    }
    if "origin" in git("remote").splitlines():
        # Only publish a canonical GitHub URL, never embedded credentials.
        match = re.fullmatch(
            r"(?:https?://(?:[^/]*@)?|ssh://git@|git@)github\.com[:/]"
            r"([\w.-]+/[\w.-]+?)(?:\.git)?/?",
            git("remote", "get-url", "origin"),
        )
        if match:
            tags["mlflow.source.git.repoURL"] = "https://github.com/" + match[1]
    return tags


def _log_split(root, split, frame, hashes, images):
    relative = f"data/processed/{split}.parquet"
    path = root / relative
    digest = hashes[relative]
    if hashlib.md5(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{relative} differs from dvc.lock. Check dvc status.")
    if not frame.reset_index(drop=True).equals(pd.read_parquet(path).reset_index(drop=True)):
        raise ValueError(f"Reload {relative}: in-memory data differs from disk.")

    key = hashlib.sha256(f"{digest}:{images}".encode()).hexdigest()[:32]
    source = get_dataset_source_from_json(
        json.dumps({"uri": path.as_uri()}),
        source_type="local",
    )

    dataset = mlflow.data.from_pandas(
        frame.astype({
            "label": str,
            "cluster": str,
        }),
        name=f"lighting-{split}",
        targets="label",
        digest=key,
        source=source,
    )


    mlflow.log_input(
        dataset, context="training" if split == "train" else "validation",
        tags={"dvc_split": digest, "dvc_images": images, "dvc_path": relative},
    )
    return dataset


def log_inputs(root, frames, params, transforms, *,
               source="notebooks/05_resnet18_scratch.ipynb"):
    """Log provenance and return the validation dataset for log_best."""
    root = Path(root).resolve()
    source = Path(source)
    if source.is_absolute():
        source = source.relative_to(root)
    if not (root / source).is_file():
        raise FileNotFoundError(f"Pass source= with the actual notebook path: {source}")
    mlflow.set_tags({
        **_git_tags(root),
        "mlflow.source.name": source.as_posix(),
        "mlflow.source.type": "NOTEBOOK" if source.suffix == ".ipynb" else "LOCAL",
        "task": "lighting-classification",
        "stage": "baseline",
        "architecture": "resnet18",
        "initialization": "scratch",
    })
    for file in ("dvc.yaml", "dvc.lock", "pyproject.toml", "uv.lock"):
        mlflow.log_artifact(str(root / file), "dvc" if file.startswith("dvc") else "uv")

    stages = yaml.safe_load((root / "dvc.lock").read_text())["stages"]
    images = next(d["md5"] for d in stages["build_manifest"]["deps"]
                  if d["path"] == "data/raw/lighting/train")
    hashes = {d["path"]: d["md5"] for d in stages["split"]["outs"]}
    stats_path = root / "data/processed/normalization.json"
    stats = json.loads(stats_path.read_text())
    mlflow.log_artifact(str(stats_path), "data")
    mlflow.log_params({
        **params, "model": "resnet18", "weights": "random", "num_classes": len(CLASSES),
        "classes": list(CLASSES), "optimizer": "AdamW", "loss": "CrossEntropyLoss",
        "selection_metric": "val_macro_f1", "image_size": stats["image_size"],
        "mean": stats["mean"], "std": stats["std"],
        "train_size": len(frames["train"]), "val_size": len(frames["val"]),
        "python_version": platform.python_version(), "torch_version": torch.__version__,
        "torchvision_version": version("torchvision"), "mlflow_version": mlflow.__version__,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    })
    inputs = {}
    for split in ("train", "val"):
        inputs[split] = _log_split(root, split, frames[split], hashes, images)
        mlflow.log_dict(A.to_dict(transforms[split]), f"transforms/{split}.json")
    return inputs["val"]


def log_best(model, history, validation, val, stats):
    """Pass the best weights returned by fit(), not the last epoch's model."""
    best = history.loc[history.val_macro_f1.idxmax()]
    epoch = int(best.epoch)
    run = mlflow.active_run()
    if run is None:
        raise RuntimeError("Resume the training run before calling log_best")
    linked = mlflow.get_run(run.info.run_id).inputs.dataset_inputs
    if not any(item.dataset.digest == validation.digest and item.dataset.name == validation.name
               for item in linked):
        raise ValueError("Validation dataset does not belong to this run")
    sizes = {
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    mlflow.log_params(sizes)
    example = np.stack([val[i][0].numpy() for i in range(2)])
    info = mlflow.pytorch.log_model(
        model.cpu().eval(), name="resnet18-scratch", input_example=example,
        serialization_format="pt2", step=epoch,
        pip_requirements=[f"{p}=={version(p).split('+')[0]}" for p in
                          ("torch", "torchvision", "numpy", "cloudpickle")],
        metadata={"classes": list(CLASSES), "normalization": stats,
                  "input": "Normalized RGB float32 NCHW", "output": "logits"},
    )
    scores = {f"best_{k}": float(v) for k, v in best.items() if k.startswith("val_")}
    mlflow.log_metrics(scores, step=epoch, model_id=info.model_id, dataset=validation)
    mlflow.log_metric("best_epoch", epoch)
    mlflow.set_tag("best_model_uri", info.model_uri)
    return info.model_uri
