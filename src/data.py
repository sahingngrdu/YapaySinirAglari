"""Dataset access and a stratified, label-agnostic split manifest."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import BASE_SEED, TEST_SIZE, derive_seed

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "bank-additional.csv"
ARCHIVE_PATH = ROOT / "data" / "raw" / "bank+marketing.zip"
UCI_ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/222/bank%2Bmarketing.zip"
TARGET = "y"
DROP_FEATURES = ["duration"]


def ensure_dataset(path: Path = DATA_PATH) -> Path:
    """Find the permitted sample CSV or fetch the official UCI archive."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE_PATH.exists():
        urllib.request.urlretrieve(UCI_ARCHIVE_URL, ARCHIVE_PATH)
    with zipfile.ZipFile(ARCHIVE_PATH) as outer:
        nested_name = next((n for n in outer.namelist() if n.endswith("bank-additional.zip")), None)
        if nested_name is None:
            raise FileNotFoundError("The UCI archive does not contain bank-additional.zip.")
        with zipfile.ZipFile(io.BytesIO(outer.read(nested_name))) as inner:
            csv_name = next((n for n in inner.namelist() if n.endswith("bank-additional.csv")), None)
            if csv_name is None:
                raise FileNotFoundError("The nested archive does not contain bank-additional.csv.")
            path.write_bytes(inner.read(csv_name))
    return path


def read_source(path: Path = DATA_PATH) -> pd.DataFrame:
    frame = pd.read_csv(ensure_dataset(path), sep=";", encoding="utf-8-sig")
    expected = {"age", "job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "duration", "campaign", "pdays", "previous", "poutcome", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed", TARGET}
    if len(frame) != 4119 or set(frame.columns) != expected:
        raise ValueError(f"Expected the UCI bank-additional.csv sample (4119 rows, 21 columns); got {frame.shape}.")
    if not set(frame[TARGET].dropna().unique()).issubset({"yes", "no"}):
        raise ValueError("Unexpected target labels; expected 'yes' and 'no'.")
    return frame


def get_xy(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = frame.drop(columns=[TARGET, *DROP_FEATURES]).copy()
    y = frame[TARGET].map({"no": 0, "yes": 1}).astype("int64")
    return X, y


def create_split_manifest(root: Path = ROOT, frame: pd.DataFrame | None = None, force: bool = False) -> pd.DataFrame:
    """Create stable row-index assignments, with aggregate class counts only."""
    frame = read_source() if frame is None else frame
    (root / "results").mkdir(parents=True, exist_ok=True)
    path = root / "dataset_split.csv"
    if path.exists() and not force:
        return pd.read_csv(path)
    y = frame[TARGET].map({"no": 0, "yes": 1}).astype("int64")
    all_idx = np.arange(len(frame))
    dev_idx, test_idx = train_test_split(
        all_idx, test_size=TEST_SIZE, stratify=y.to_numpy(), random_state=derive_seed("data-split")
    )
    rows = []
    for partition, indices in (("development", np.sort(dev_idx)), ("independent_test", np.sort(test_idx))):
        positives = int(y.iloc[indices].sum())
        n = int(len(indices))
        negatives = n - positives
        for original_index in indices:
            rows.append({
                "partition": partition,
                "original_index": int(original_index),
                "partition_size": n,
                "positive_count": positives,
                "negative_count": negatives,
                "positive_rate": positives / n,
            })
    manifest = pd.DataFrame(rows).sort_values(["partition", "original_index"], kind="stable")
    manifest.to_csv(path, index=False)
    summary = manifest.drop_duplicates("partition")[
        ["partition", "partition_size", "positive_count", "negative_count", "positive_rate"]
    ]
    summary.to_csv(root / "results" / "split_summary.csv", index=False)
    return manifest


def load_development(root: Path = ROOT) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return development rows and the feature-only independent-test frame."""
    frame = read_source()
    X, y = get_xy(frame)
    manifest = create_split_manifest(root, frame)
    dev_idx = manifest.loc[manifest.partition == "development", "original_index"].to_numpy(dtype=int)
    test_idx = manifest.loc[manifest.partition == "independent_test", "original_index"].to_numpy(dtype=int)
    return X.iloc[dev_idx].copy(), y.iloc[dev_idx].copy(), X.iloc[test_idx].copy()


def get_test_labels_after_lock(root: Path = ROOT) -> tuple[np.ndarray, pd.DataFrame]:
    """Load independent labels only after the lock-commit gate in project.py."""
    frame = read_source()
    X, y = get_xy(frame)
    manifest = pd.read_csv(root / "dataset_split.csv")
    test_idx = manifest.loc[manifest.partition == "independent_test", "original_index"].to_numpy(dtype=int)
    return y.iloc[test_idx].to_numpy(dtype=int), X.iloc[test_idx].copy()


def seed_manifest() -> dict:
    return {
        "base_seed": BASE_SEED,
        "derivation": "SHA-256(base_seed | stage labels), first 32 bits masked to a non-negative 31-bit integer",
        "base_library_streams": {"python": derive_seed("python-global"), "numpy": derive_seed("numpy-global"), "torch": derive_seed("torch-global")},
        "per_fit_library_stream_derivation": "derive_seed(fit_seed, python|numpy|torch); DataLoader order derives from derive_seed(fit_seed, minibatch-order)",
        "data_split": derive_seed("data-split"),
        "random_search_candidates": derive_seed("random-search-candidates"),
        "outer_cv_random_state": derive_seed("outer-cv"),
        "inner_cv_random_states_by_outer_fold": [derive_seed("inner-cv", outer) for outer in range(1, 4)],
        "final_inner_cv_random_state": derive_seed("final-inner-cv"),
        "final_weight_initialization_seeds": [derive_seed("final-weights", i) for i in range(3)],
        "final_monitor_split": derive_seed("final-monitor-split"),
        "bootstrap": derive_seed("test-bootstrap"),
    }
