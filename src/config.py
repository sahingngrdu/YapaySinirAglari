"""Frozen experiment settings for the Bank Marketing MLP study."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

BASE_SEED = 14037  # Derived from the user-provided suffix and course year.
MAX_EPOCHS = 150
EARLY_STOP_PATIENCE = 15
MONITOR_FRACTION = 0.15
BATCH_SIZE_DEFAULT = 64
WEIGHT_DECAY_DEFAULT = 1e-4
LR_SCHEDULER = {"factor": 0.5, "patience": 5, "min_lr": 1e-5}
CV_SPLITS = 3
TEST_SIZE = 0.20
BOOTSTRAP_REPLICATES = 1000


def derive_seed(*parts: object) -> int:
    """Derive stable 31-bit seeds without Python's process-randomized hash()."""
    payload = "|".join([str(BASE_SEED), *(str(part) for part in parts)])
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:4], "big") & 0x7FFFFFFF


MANUAL_CANDIDATES = [
    {"candidate_id": "M1", "optimizer": "AdamW", "hidden_layers": [32], "activation": "relu", "scaler": "standard", "learning_rate": 0.001, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.0, "clip_outliers": False, "scheduler": True, "momentum": 0.9},
    {"candidate_id": "M2", "optimizer": "Adam", "hidden_layers": [32], "activation": "relu", "scaler": "standard", "learning_rate": 0.001, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.0, "clip_outliers": False, "scheduler": True, "momentum": 0.9},
    {"candidate_id": "M3", "optimizer": "SGD", "hidden_layers": [32], "activation": "relu", "scaler": "standard", "learning_rate": 0.001, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.0, "clip_outliers": False, "scheduler": True, "momentum": 0.9},
    {"candidate_id": "M4", "optimizer": "AdamW", "hidden_layers": [32], "activation": "relu", "scaler": "minmax", "learning_rate": 0.001, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.0, "clip_outliers": False, "scheduler": True, "momentum": 0.9},
    {"candidate_id": "M5", "optimizer": "AdamW", "hidden_layers": [64, 32], "activation": "relu", "scaler": "standard", "learning_rate": 0.001, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.0, "clip_outliers": False, "scheduler": True, "momentum": 0.9},
    {"candidate_id": "M6", "optimizer": "AdamW", "hidden_layers": [32], "activation": "relu", "scaler": "standard", "learning_rate": 0.001, "weight_decay": 1e-4, "batch_size": 64, "dropout": 0.0, "clip_outliers": False, "scheduler": False, "momentum": 0.9},
]


def random_candidates() -> list[dict]:
    """Return exactly two seeded random configurations per optimizer."""
    rng = np.random.default_rng(derive_seed("random-search-candidates"))
    hidden_options = [[16], [32], [64], [64, 32], [128, 64]]
    scalers = ["standard", "minmax", "robust"]
    activations = ["relu", "tanh"]
    decays = [0.0, 1e-5, 1e-4, 1e-3]
    batches = [32, 64, 128]
    candidates: list[dict] = []
    for optimizer in ["SGD", "Adam", "AdamW"]:
        for replicate in (1, 2):
            low, high = (1e-3, 1e-1) if optimizer == "SGD" else (1e-4, 1e-2)
            candidates.append({
                "candidate_id": f"R{len(candidates) + 1}",
                "optimizer": optimizer,
                "hidden_layers": list(hidden_options[int(rng.integers(len(hidden_options)))]),
                "activation": str(rng.choice(activations)),
                "scaler": str(rng.choice(scalers)),
                "learning_rate": float(10 ** rng.uniform(np.log10(low), np.log10(high))),
                "weight_decay": float(rng.choice(decays)),
                "batch_size": int(rng.choice(batches)),
                "dropout": float(rng.choice([0.0, 0.2])),
                "clip_outliers": bool(rng.choice([False, True])),
                "scheduler": True,
                "momentum": 0.9,
                "optimizer_replicate": replicate,
                "learning_rate_range": [low, high],
            })
    return candidates


RANDOM_CANDIDATES = random_candidates()


def write_configs(root: Path) -> None:
    configs = root / "configs"
    configs.mkdir(parents=True, exist_ok=True)
    (configs / "manual_candidates.json").write_text(json.dumps(MANUAL_CANDIDATES, indent=2), encoding="utf-8")
    (configs / "random_search_candidates.json").write_text(json.dumps(RANDOM_CANDIDATES, indent=2), encoding="utf-8")
    training = {
        "base_seed": BASE_SEED,
        "seed_derivation": "SHA-256(base_seed | stage labels), first 32 bits masked to non-negative 31-bit integer",
        "separate_python_numpy_torch_streams": True,
        "cv_splits": CV_SPLITS,
        "test_size": TEST_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping": {"enabled": True, "patience": EARLY_STOP_PATIENCE, "monitor": "binary_cross_entropy", "restore_best_weights": True},
        "monitor_fraction_of_inner_training": MONITOR_FRACTION,
        "scheduler": {"name": "ReduceLROnPlateau", **LR_SCHEDULER},
        "selection_metric": "average_precision",
        "decision_threshold": 0.5,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "device": "cpu",
    }
    (configs / "training.json").write_text(json.dumps(training, indent=2), encoding="utf-8")
