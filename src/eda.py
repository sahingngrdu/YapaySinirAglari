"""Leakage-safe exploratory analysis using the development partition only."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import BASE_SEED, derive_seed, write_configs
from .data import ROOT, create_split_manifest, get_xy, read_source

FIGURES = ROOT / "figures"
EDA_DIR = ROOT / "results" / "eda"


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "figure.dpi": 150, "savefig.dpi": 220,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _draw_nested_flow() -> None:
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set(xlim=(0, 11), ylim=(0, 5.2)); ax.axis("off")
    boxes = [
        (0.3, 3.9, 2.0, 0.75, "bank-additional.csv\n4.119 kayıt"),
        (3.0, 3.9, 2.1, 0.75, "Stratified split\n%80 geliştirme"),
        (5.8, 3.9, 2.1, 0.75, "Dış StratifiedKFold\n3 kat"),
        (8.7, 3.9, 2.0, 0.75, "Bağımsız test\n%20, kilitli"),
        (5.7, 2.25, 2.3, 0.85, "İç StratifiedKFold\n3 kat, AP seçimi"),
        (2.7, 0.55, 2.4, 0.9, "Manuel arama\nM1-M6"),
        (5.7, 0.55, 2.4, 0.9, "Rastgele arama\nR1-R6"),
        (8.7, 0.55, 2.0, 0.9, "Seçilen MLP\n+ referanslar"),
    ]
    for x, y, w, h, label in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", linewidth=1.2,
                               edgecolor="#2563EB", facecolor="#EFF6FF")
        ax.add_patch(patch); ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=9, color="#172554")
    arrows = [((2.3,4.28),(3,4.28)),((5.1,4.28),(5.8,4.28)),((5.1,4.05),(8.7,4.05)),((6.85,3.9),(6.85,3.1)),((5.7,2.65),(5.1,1.45)),((6.85,2.25),(6.85,1.45)),((8.0,2.65),(9.65,1.45)),((9.65,3.9),(9.65,1.45))]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color="#64748B", linewidth=1.2))
    ax.text(0.35, 2.7, "Her katın iç eğitiminde:\nfit %85 -> imputer/scaler/encoder\nmonitor %15 -> BCE, early stopping\ninner validation -> AP\nouter validation -> dış performans", fontsize=9, va="center", color="#334155")
    _save(fig, "figure1_nested_cv_flow.png")


def run_eda() -> dict:
    """Prepare the split and write descriptive outputs from development rows."""
    _style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    write_configs(ROOT)
    source = read_source()
    manifest = create_split_manifest(ROOT, source)
    X, y = get_xy(source)
    dev_idx = manifest.loc[manifest.partition == "development", "original_index"].to_numpy(dtype=int)
    X_dev, y_dev = X.iloc[dev_idx].copy(), y.iloc[dev_idx].copy()

    numeric_cols = list(X_dev.select_dtypes(include=["number"]).columns)
    categorical_cols = [c for c in X_dev.columns if c not in numeric_cols]
    quality_rows = []
    for col in X_dev.columns:
        series = X_dev[col]
        quality_rows.append({
            "variable": col, "role": "input", "dtype": str(series.dtype),
            "n_unique": int(series.nunique(dropna=False)), "missing_count": int(series.isna().sum()),
            "unknown_count": int((series.astype("string") == "unknown").sum()) if col in categorical_cols else 0,
        })
    quality_rows.append({"variable": "y", "role": "target", "dtype": str(y_dev.dtype), "n_unique": int(y_dev.nunique()), "missing_count": int(y_dev.isna().sum()), "unknown_count": 0})
    pd.DataFrame(quality_rows).to_csv(EDA_DIR / "variable_quality.csv", index=False)

    class_counts = y_dev.value_counts().reindex([0, 1], fill_value=0)
    class_table = pd.DataFrame({
        "class": ["no", "yes"], "count": [int(class_counts.loc[0]), int(class_counts.loc[1])],
        "share": [float(class_counts.loc[0] / len(y_dev)), float(class_counts.loc[1] / len(y_dev))],
    })
    class_table.to_csv(EDA_DIR / "class_distribution.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.8, 3.8))
    bars = ax.bar(class_table["class"], class_table["count"], color=["#2563EB", "#F97316"], width=0.58)
    ax.set(title="Geliştirme kümesinde hedef sınıf dağılımı", ylabel="Gözlem sayısı", xlabel="Vadeli mevduat aboneliği")
    for bar, share in zip(bars, class_table["share"]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+len(y_dev)*0.012, f"{int(bar.get_height()):,}\n{share:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(class_table["count"])*1.18)
    _save(fig, "figure2_class_distribution.png")

    summary = X_dev[numeric_cols].describe().T
    summary["median"] = X_dev[numeric_cols].median()
    summary["iqr"] = X_dev[numeric_cols].quantile(0.75) - X_dev[numeric_cols].quantile(0.25)
    summary = summary.rename(columns={"mean":"mean", "std":"sd", "min":"minimum", "max":"maximum"})
    summary[["mean", "median", "sd", "iqr", "minimum", "maximum"]].to_csv(EDA_DIR / "numerical_summary.csv")
    outlier_rows = []
    for col in numeric_cols:
        q1, q3 = X_dev[col].quantile([0.25, 0.75]); iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (X_dev[col] < low) | (X_dev[col] > high)
        structural_999 = int((X_dev[col] == 999).sum()) if col == "pdays" else 0
        outlier_rows.append({"variable": col, "q1": q1, "q3": q3, "iqr": iqr, "iqr_lower": low, "iqr_upper": high,
                             "flagged_count": int(mask.sum()), "flagged_share": float(mask.mean()), "pdays_999_structural_count": structural_999,
                             "action": "retain; 999 is a no-contact code" if col == "pdays" else "retain; evaluate fold-local clipping candidate"})
    pd.DataFrame(outlier_rows).to_csv(EDA_DIR / "iqr_outlier_summary.csv", index=False)
    fig, axes = plt.subplots(2, 5, figsize=(14, 6.5))
    for ax, col in zip(axes.flat, numeric_cols):
        ax.hist(X_dev[col].dropna(), bins=25, color="#2563EB", edgecolor="white", alpha=0.9)
        ax.set_title(col); ax.set_ylabel("Sayı")
    for ax in axes.flat[len(numeric_cols):]: ax.axis("off")
    _save(fig, "figure3_numeric_histograms.png")
    fig, axes = plt.subplots(2, 5, figsize=(14, 5.6))
    for ax, col in zip(axes.flat, numeric_cols):
        ax.boxplot(X_dev[col].dropna(), vert=False, patch_artist=True,
                   boxprops={"facecolor":"#BFDBFE", "edgecolor":"#2563EB"},
                   medianprops={"color":"#172554"}, flierprops={"markersize":2})
        ax.set_title(col); ax.set_xlabel("")
    for ax in axes.flat[len(numeric_cols):]: ax.axis("off")
    _save(fig, "figure4_numeric_boxplots.png")
    corr = X_dev[numeric_cols].corr(method="pearson")
    corr.to_csv(EDA_DIR / "numeric_correlation.csv")
    fig, ax = plt.subplots(figsize=(9.4, 7.4))
    image = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(numeric_cols)), labels=numeric_cols, rotation=55, ha="right")
    ax.set_yticks(np.arange(len(numeric_cols)), labels=numeric_cols)
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.iloc[i,j]) > 0.55 else "#172554")
    fig.colorbar(image, ax=ax, shrink=0.78, label="Pearson r")
    ax.set_title("Geliştirme kümesindeki sayısal özellik korelasyonları")
    _save(fig, "figure5_numeric_correlation.png")

    freq_rows = []
    for col in categorical_cols:
        counts = X_dev[col].fillna("<missing>").value_counts(dropna=False)
        for level, count in counts.items():
            freq_rows.append({"variable": col, "category": str(level), "count": int(count), "share": float(count / len(X_dev))})
    freq = pd.DataFrame(freq_rows)
    freq.to_csv(EDA_DIR / "categorical_frequencies.csv", index=False)
    fig, axes = plt.subplots(3, 4, figsize=(15, 10))
    for ax, col in zip(axes.flat, categorical_cols):
        counts = X_dev[col].fillna("<missing>").astype(str).value_counts()
        ordered = counts.sort_values(ascending=True)
        colors = ["#F97316" if label == "unknown" else "#2563EB" for label in ordered.index]
        ax.barh(ordered.index, ordered.values, color=colors)
        ax.set_title(col); ax.set_xlabel("Sayı"); ax.tick_params(axis="y", labelsize=7)
    for ax in axes.flat[len(categorical_cols):]: ax.axis("off")
    fig.suptitle("Kategorik özellik frekansları (unknown turuncu)", y=1.01, fontsize=13)
    _save(fig, "figure6_categorical_frequencies.png")

    target_summary = X_dev.copy()
    target_summary["y"] = y_dev.to_numpy()
    selected = ["age", "campaign", "pdays", "previous", "emp.var.rate", "euribor3m", "nr.employed"]
    by_class_rows = []
    for class_value, class_label in ((0, "no"), (1, "yes")):
        group = target_summary.loc[target_summary.y == class_value, selected]
        for feature in selected:
            by_class_rows.append({"class":class_label,"class_value":class_value,"variable":feature,
                                  "mean":float(group[feature].mean()),"median":float(group[feature].median()),"sd":float(group[feature].std(ddof=1))})
    pd.DataFrame(by_class_rows).to_csv(EDA_DIR / "selected_features_by_class.csv", index=False)

    metadata = {
        "dataset": "UCI Bank Marketing, bank-additional.csv",
        "source_rows": int(len(source)), "raw_input_columns": 20, "model_input_columns_after_duration_drop": int(X_dev.shape[1]),
        "target": "y (yes=1, no=0)", "development_rows": int(len(X_dev)), "independent_test_rows": int(len(source)-len(X_dev)),
        "exact_duplicate_rows": int(source.duplicated().sum()), "missing_cells_in_development_inputs": int(X_dev.isna().sum().sum()),
        "duration_dropped_before_modeling": True, "unknown_kept_as_category": True,
        "base_seed": BASE_SEED, "development_positive_rate": float(y_dev.mean()),
        "hypotheses": [
            "M1 ile M4 karşılaştırması: MinMaxScaler, StandardScaler'a göre AP'yi değiştirebilir; uzun kuyruk ve ölçek farkları rol oynar.",
            "M1 ile M5 karşılaştırması: (64, 32) katmanları tek 32 birimli katmana göre AP'yi artırabilir; daha fazla parametre aşırı uyum riskini de yükseltebilir.",
            "M1-M3 karşılaştırması: optimizer seçimi yakınsama ve AP'yi etkiler; SGD için manuel aramada sabit 0.001 öğrenme oranının yavaş kalması beklenir.",
            "Rastgele aramada fold-local yüzde birlik kırpma, aşırı kuyruklu sayısal özelliklerde AP'yi iyileştirebilir; pdays=999 ayrı temas-yok kodu olarak korunur.",
        ],
    }
    (EDA_DIR / "eda_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    _draw_nested_flow()
    print(f"EDA tamamlandı: {len(X_dev)} geliştirme gözlemi, {X_dev.shape[1]} model girdisi; test etiketleri kullanılmadı.")
    return metadata


if __name__ == "__main__":
    run_eda()
