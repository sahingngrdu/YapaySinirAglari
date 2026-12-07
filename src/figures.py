"""Publication-ready figures generated only from saved experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay

from .data import ROOT

FIGURES = ROOT / "figures"


def setup() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.titlesize":10,
                         "figure.dpi":150, "savefig.dpi":220, "axes.spines.top":False,
                         "axes.spines.right":False})


def _save(fig, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_search_comparison(results_path: Path = ROOT / "results" / "final_search_results.csv") -> None:
    setup(); data = pd.read_csv(results_path).sort_values(["method", "candidate_id"], kind="stable")
    colors = ["#2563EB" if method == "manual" else "#F97316" for method in data.method]
    fig, ax = plt.subplots(figsize=(10.5, 4.3))
    positions = np.arange(len(data))
    ax.bar(positions, data.mean_ap, yerr=data.sd_ap, capsize=3, color=colors, alpha=0.88)
    ax.set_xticks(positions, data.candidate_id)
    ax.set_ylabel("İç CV average precision (ortalama ± SD)")
    ax.set_xlabel("Aday yapılandırması")
    ax.set_title("Geliştirme kümesindeki manuel ve rastgele arama adayları")
    ax.axvline(5.5, color="#94A3B8", linestyle="--", linewidth=1)
    ax.text(2.5, 0.98, "Manuel M1-M6", transform=ax.get_xaxis_transform(), ha="center", color="#1D4ED8")
    ax.text(8.5, 0.98, "Rastgele R1-R6", transform=ax.get_xaxis_transform(), ha="center", color="#C2410C")
    top = float((data.mean_ap + data.sd_ap.fillna(0)).max() * 1.2)
    ax.set_ylim(0, min(1.02, max(0.2, top)))
    _save(fig, "figure7_final_search_comparison.png")


def plot_nested_cv(results_path: Path = ROOT / "results" / "outer_cv_summary.csv") -> None:
    setup(); data = pd.read_csv(results_path)
    order = ["DummyClassifier", "LogisticRegression", "MLP_manual", "MLP_random"]
    data = data.set_index("model").reindex(order).dropna(subset=["average_precision_mean"]).reset_index()
    colors = ["#94A3B8", "#64748B", "#2563EB", "#F97316"][:len(data)]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(data))
    ax.bar(x, data.average_precision_mean, yerr=data.average_precision_sd, capsize=4, color=colors)
    ax.set_xticks(x, data.model, rotation=12, ha="right")
    ax.set_ylabel("Dış kat AP (ortalama ± örnek SD, n=3)")
    ax.set_title("Nested CV dış katlarında yöntem karşılaştırması")
    top = float((data.average_precision_mean + data.average_precision_sd.fillna(0)).max()*1.2)
    ax.set_ylim(0, min(1.02, top))
    _save(fig, "figure8_nested_cv_comparison.png")


def plot_architecture(config: dict, n_input: int, parameter_count: int) -> None:
    setup()
    layers = [int(n_input), *[int(x) for x in config["hidden_layers"]], 1]
    labels = [f"Girdi\n{layers[0]} kodlanmış özellik", *[f"Gizli {i}\n{v} birim\n{config['activation']}" for i,v in enumerate(layers[1:-1],1)], "Çıkış\n1 logit"]
    n = len(labels); fig, ax = plt.subplots(figsize=(10, 3.5)); ax.set(xlim=(0,n),ylim=(0,1)); ax.axis("off")
    xs = np.linspace(0.55, n-0.45, n)
    for i,(x,label,width) in enumerate(zip(xs,labels,layers)):
        box=FancyBboxPatch((x-0.42,0.34),0.84,0.34,boxstyle="round,pad=0.03,rounding_size=0.04",
                           facecolor="#EFF6FF" if i<n-1 else "#FFF7ED",edgecolor="#2563EB" if i<n-1 else "#F97316",linewidth=1.2)
        ax.add_patch(box); ax.text(x,0.51,label,ha="center",va="center",fontsize=8)
        if i<n-1:
            ax.add_patch(FancyArrowPatch((x+0.43,0.51),(xs[i+1]-0.45,0.51),arrowstyle="-|>",mutation_scale=11,color="#64748B"))
    ax.text(0.5,0.11,"Eğitim: BCEWithLogitsLoss(logit, y)   |   Tahmin: sigmoid(logit)   |   Sınıf: olasılık ≥ 0,50",fontsize=9,ha="center",transform=ax.transAxes,color="#334155")
    ax.text(0.5,0.89,f"Öğrenilebilir parametre sayısı: {parameter_count:,}   |   Dropout: {config.get('dropout',0.0)}",ha="center",transform=ax.transAxes,fontsize=10,fontweight="bold")
    _save(fig,"figure9_final_mlp_architecture.png")


def plot_training_history(history_path: Path = ROOT / "results" / "training_history.csv", primary_seed: int | None = None) -> None:
    setup(); data = pd.read_csv(history_path)
    subset = data.loc[data.stage == "final_model"].copy()
    if primary_seed is not None:
        subset = subset.loc[subset.seed == primary_seed]
    if subset.empty:
        return
    run_id = subset.run_id.iloc[0] if "run_id" in subset else None
    if run_id is not None:
        subset = subset.loc[subset.run_id == run_id]
    fig, axes = plt.subplots(1,2,figsize=(10,3.8))
    axes[0].plot(subset.epoch,subset.training_bce,label="Eğitim BCE",color="#2563EB")
    axes[0].plot(subset.epoch,subset.monitor_bce,label="İzleme BCE",color="#F97316")
    axes[0].set(xlabel="Epoch",ylabel="BCE kaybı",title="Eğitim ve erken durdurma izlemesi"); axes[0].legend(frameon=False)
    axes[1].step(subset.epoch,subset.learning_rate,where="post",color="#7C3AED")
    axes[1].set(xlabel="Epoch",ylabel="Öğrenme oranı",title="Epoch başına öğrenme oranı"); axes[1].set_yscale("log")
    _save(fig,"figure10_training_control.png")


def plot_test_results(predictions: pd.DataFrame, y_true: np.ndarray, metrics_path: Path = ROOT / "results" / "test_metrics.csv") -> None:
    setup()
    from sklearn.metrics import confusion_matrix
    models = [("MLP (ana seed)", predictions["mlp_seed_1_probability"].to_numpy()),
              ("Logistic Regression", predictions["logistic_probability"].to_numpy())]
    fig, axes = plt.subplots(1,2,figsize=(8.5,3.8))
    for ax,(title,prob) in zip(axes,models):
        cm=confusion_matrix(y_true,(prob>=0.5).astype(int),labels=[0,1])
        ax.imshow(cm,cmap="Blues")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,f"{v}",ha="center",va="center",fontsize=12,color="white" if v>cm.max()*0.55 else "#172554")
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Hayır","Evet"],yticklabels=["Hayır","Evet"],xlabel="Tahmin",ylabel="Gerçek",title=title)
    fig.suptitle("Bağımsız test karışıklık matrisleri (eşik 0,50)")
    _save(fig,"figure11_test_confusion_matrices.png")

    from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
    fig, axes = plt.subplots(1,2,figsize=(10,4.1))
    for title,prob in models:
        RocCurveDisplay.from_predictions(y_true,prob,name=title,ax=axes[0])
        PrecisionRecallDisplay.from_predictions(y_true,prob,name=title,ax=axes[1])
    axes[0].plot([0,1],[0,1],linestyle="--",color="#94A3B8",linewidth=1)
    axes[0].set_title("ROC eğrisi"); axes[1].set_title("Precision-Recall eğrisi")
    axes[0].set_ylabel("Duyarlılık"); axes[1].set_ylabel("Precision")
    _save(fig,"figure12_test_roc_pr.png")
