"""PyTorch binary MLP, fit-only preprocessing, and early-stopping controls."""
from __future__ import annotations

import random
import time
import warnings
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import EARLY_STOP_PATIENCE, LR_SCHEDULER, MAX_EPOCHS, derive_seed
from .preprocess import build_preprocessor

torch.set_num_threads(1)


def set_seed(seed: int) -> None:
    python_seed = derive_seed(seed, "python")
    numpy_seed = derive_seed(seed, "numpy")
    torch_seed = derive_seed(seed, "torch")
    random.seed(python_seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_network(n_features: int, config: dict) -> nn.Module:
    blocks: list[nn.Module] = []
    width = n_features
    activation = nn.ReLU if config.get("activation", "relu").lower() == "relu" else nn.Tanh
    for units in config["hidden_layers"]:
        blocks.extend([nn.Linear(width, int(units)), activation()])
        dropout = float(config.get("dropout", 0.0))
        if dropout > 0:
            blocks.append(nn.Dropout(dropout))
        width = int(units)
    blocks.append(nn.Linear(width, 1))
    return nn.Sequential(*blocks)


def learnable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@dataclass
class FitResult:
    model: nn.Module
    preprocessor: object
    history: list[dict]
    metadata: dict
    warnings: list[str]


def _optimizer(model: nn.Module, config: dict):
    name = config["optimizer"].lower()
    common = {"lr": float(config["learning_rate"]), "weight_decay": float(config.get("weight_decay", 0.0))}
    if name == "adam":
        return torch.optim.Adam(model.parameters(), **common)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), **common)
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), momentum=float(config.get("momentum", 0.9)), **common)
    raise ValueError(f"Unknown optimizer: {config['optimizer']}")


def fit_mlp(X_fit, y_fit, X_monitor, y_monitor, config: dict, seed: int, context: dict | None = None) -> FitResult:
    context = context or {}
    started = time.perf_counter()
    set_seed(seed)
    preprocessor = build_preprocessor(X_fit, config)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x_fit = np.asarray(preprocessor.fit_transform(X_fit), dtype=np.float32)
        x_monitor = np.asarray(preprocessor.transform(X_monitor), dtype=np.float32)
    warn_text = [f"preprocessing: {w.message}" for w in caught]
    y_fit_array = np.asarray(y_fit, dtype=np.float32).reshape(-1, 1)
    y_monitor_array = np.asarray(y_monitor, dtype=np.float32).reshape(-1, 1)
    model = make_network(x_fit.shape[1], config)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = _optimizer(model, config)
    scheduler = None
    if config.get("scheduler", True):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=LR_SCHEDULER["factor"],
            patience=LR_SCHEDULER["patience"], min_lr=LR_SCHEDULER["min_lr"],
        )
    generator = torch.Generator(device="cpu")
    generator.manual_seed(derive_seed(seed, "minibatch-order"))
    dataset = TensorDataset(torch.from_numpy(x_fit), torch.from_numpy(y_fit_array))
    loader = DataLoader(dataset, batch_size=int(config.get("batch_size", 64)), shuffle=True, generator=generator, num_workers=0)
    monitor_x_tensor = torch.from_numpy(x_monitor)
    monitor_y_tensor = torch.from_numpy(y_monitor_array)
    best_loss = float("inf")
    best_epoch = 0
    best_weights = None
    stale_epochs = 0
    history = []
    status = "max_epochs"
    stop_epoch = MAX_EPOCHS
    for epoch in range(1, MAX_EPOCHS + 1):
        epoch_start = time.perf_counter()
        lr_used = float(optimizer.param_groups[0]["lr"])
        model.train()
        total_train_loss = 0.0
        total_rows = 0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                warn_text.append(f"non-finite training loss at epoch {epoch}")
                status = "non_finite_loss"
                stop_epoch = epoch
                break
            loss.backward()
            optimizer.step()
            total_train_loss += float(loss.detach()) * len(xb)
            total_rows += len(xb)
        if status == "non_finite_loss":
            break
        train_loss = total_train_loss / max(total_rows, 1)
        model.eval()
        with torch.no_grad():
            monitor_loss = float(criterion(model(monitor_x_tensor), monitor_y_tensor))
        if not np.isfinite(monitor_loss):
            warn_text.append(f"non-finite monitor loss at epoch {epoch}")
            status = "non_finite_monitor_loss"
            stop_epoch = epoch
            break
        if scheduler is not None:
            scheduler.step(monitor_loss)
        history.append({
            **context, "seed": int(seed), "epoch": epoch,
            "training_bce": train_loss, "monitor_bce": monitor_loss,
            "learning_rate": lr_used, "epoch_seconds": time.perf_counter() - epoch_start,
        })
        if monitor_loss < best_loss:
            best_loss = monitor_loss
            best_epoch = epoch
            best_weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= EARLY_STOP_PATIENCE:
            status = "early_stopped"
            stop_epoch = epoch
            break
    if best_weights is None:
        raise RuntimeError(f"Training failed without a finite monitor checkpoint: {warn_text}")
    model.load_state_dict(best_weights)
    meta = {
        "seed": int(seed), "best_epoch": int(best_epoch), "stopped_epoch": int(stop_epoch),
        "best_monitor_bce": float(best_loss), "epochs_recorded": len(history),
        "elapsed_seconds": float(time.perf_counter() - started), "status": status,
        "parameter_count": learnable_parameter_count(model), "n_fit": len(X_fit), "n_monitor": len(X_monitor),
        "n_transformed_features": int(x_fit.shape[1]),
        "rng_seeds": {"python": derive_seed(seed, "python"), "numpy": derive_seed(seed, "numpy"),
                      "torch": derive_seed(seed, "torch"), "minibatch_order": derive_seed(seed, "minibatch-order")},
    }
    return FitResult(model, preprocessor, history, meta, warn_text)


def predict_mlp(result: FitResult, X) -> np.ndarray:
    features = np.asarray(result.preprocessor.transform(X), dtype=np.float32)
    result.model.eval()
    with torch.no_grad():
        logits = result.model(torch.from_numpy(features)).reshape(-1)
        return torch.sigmoid(logits).cpu().numpy().astype(float)
