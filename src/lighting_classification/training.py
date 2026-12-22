"""ResNet18 from scratch. No tracking server required."""
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.models import resnet18

from .data import CLASSES
from .metrics import make_metrics
from .utils import seed_all


def _epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    metrics = make_metrics(device)
    total = torch.zeros((), device=device)
    criterion = nn.CrossEntropyLoss()

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.detach() * len(y)
            metrics.update(logits.detach().argmax(1), y)

    scores = {k: v.item() for k, v in metrics.compute().items()}
    return {"loss": total.item() / len(loader.dataset), **scores}


def fit(train, val, output: Path, *, seed=42, epochs=30, batch_size=32,
        workers=4, lr=1e-3, weight_decay=1e-2, on_epoch=None):
    """Return the best model, epoch history and ordered validation predictions."""
    seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    options = dict(batch_size=batch_size, num_workers=workers,
                   pin_memory=device.type == "cuda", persistent_workers=workers > 0)
    train_loader = DataLoader(train, shuffle=True, **options,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val, shuffle=False, **options)
    model = resnet18(weights=None, num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "best.pt"
    history, best = [], -1.0

    for epoch in range(1, epochs + 1):
        tr = _epoch(model, train_loader, device, optimizer)
        va = _epoch(model, val_loader, device)
        row = {f"train_{k}": v for k, v in tr.items()}
        row.update({f"val_{k}": v for k, v in va.items()})
        history.append({"epoch": epoch, **row})
        if va["macro_f1"] > best:
            best = va["macro_f1"]
            torch.save({"epoch": epoch, "classes": CLASSES,
                        "model_state_dict": model.state_dict()}, checkpoint)
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(f"{epoch:02}/{epochs}  loss {tr['loss']:.4f}/{va['loss']:.4f}  "
              f"val F1 {va['macro_f1']:.4f}  acc {va['accuracy']:.4f}")
        if on_epoch:
            on_epoch(row, step=epoch)

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        probs = torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in val_loader])
    result = pd.DataFrame(probs.numpy(), columns=[f"prob_{c}" for c in CLASSES])
    result["prediction"] = [CLASSES[i] for i in probs.argmax(1).tolist()]
    result["confidence"] = probs.amax(1).numpy()
    result["correct"] = probs.argmax(1).numpy() == val.targets
    result["absolute_error"] = abs(probs.argmax(1).numpy() - val.targets)
    return model.cpu(), pd.DataFrame(history), result
