from math import isfinite
from pathlib import Path

import mlflow
import pandas as pd
import torch
from tqdm.auto import tqdm

from .data import CLASSES
from .metrics import make_metrics


def train_epoch(model, train_loader, optimizer, criterion, device):
    model.train()

    metrics = make_metrics(device)
    running_loss = torch.zeros((), device=device)
    total = 0

    for data, target in tqdm(train_loader, desc="Training", leave=False):
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(data)
        loss = criterion(logits, target)

        loss.backward()
        optimizer.step()

        running_loss += loss.detach() * len(target)
        total += len(target)

        metrics.update(logits.detach().argmax(dim=1), target)

    if not total:
        raise ValueError("Empty training loader")

    scores = {k: v.item() for k, v in metrics.compute().items()}

    return {"loss": running_loss.item() / total, **scores}


@torch.no_grad()
def validate_epoch(model, val_loader, criterion, device):
    model.eval()

    metrics = make_metrics(device)
    running_loss = torch.zeros((), device=device)
    total = 0

    for data, target in tqdm(val_loader, desc="Validation", leave=False):
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        logits = model(data)
        loss = criterion(logits, target)

        running_loss += loss * len(target)
        total += len(target)

        metrics.update(logits.argmax(dim=1), target)

    if not total:
        raise ValueError("Empty validation loader")

    scores = {k: v.item() for k, v in metrics.compute().items()}

    return {"loss": running_loss.item() / total, **scores}


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    experiment_dir,
    num_epochs=10,
    *,
    selection_metric="val_macro_f1",
    maximize=True,
):
    path = Path(experiment_dir)
    path.mkdir(parents=True, exist_ok=True)

    checkpoint = path / "best_model.pth"
    history = []

    best_score = -float("inf") if maximize else float("inf")

    for epoch in range(1, num_epochs + 1):
        print(f"Epoch {epoch}/{num_epochs}")

        train = train_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val = validate_epoch(
            model, val_loader, criterion, device
        )

        scores = {f"train_{k}": v for k, v in train.items()}
        scores.update({f"val_{k}": v for k, v in val.items()})

        history.append({"epoch": epoch, **scores})

        score = scores[selection_metric]

        if not isfinite(score):
            raise ValueError(f"Invalid {selection_metric}: {score}")

        improved = score > best_score if maximize else score < best_score

        if improved:
            best_score = score
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)

        pd.DataFrame(history).to_csv(path / "history.csv", index=False)

        print(f"Train loss: {train['loss']:.4f}")
        print(f"Val loss:   {val['loss']:.4f}")
        print(f"{selection_metric}: {score:.4f}")
        print(f"Best: {best_score:.4f}")

        if mlflow.active_run() is not None:
            mlflow.log_metrics(scores, step=epoch)

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )

    return pd.DataFrame(history), best_epoch


@torch.no_grad()
def predict(model, loader, device):
    model.eval()

    probs = []
    targets = []

    for data, target in loader:
        data = data.to(device, non_blocking=True)

        logits = model(data)

        probs.append(logits.softmax(dim=1).cpu())
        targets.append(target.cpu())

    probs = torch.cat(probs)
    targets = torch.cat(targets)

    pred = probs.argmax(dim=1)
    errors = (pred - targets).abs()

    result = pd.DataFrame(
        probs.numpy(),
        columns=[f"prob_{c}" for c in CLASSES],
    )

    result["prediction"] = [CLASSES[i] for i in pred.tolist()]
    result["confidence"] = probs.amax(dim=1).numpy()
    result["correct"] = errors.eq(0).numpy()
    result["absolute_error"] = errors.numpy()

    return result
