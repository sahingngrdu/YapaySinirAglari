"""Nested cross-validation and development-only hyperparameter selection."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from .config import (BASE_SEED, CV_SPLITS, MANUAL_CANDIDATES, MONITOR_FRACTION,
                     RANDOM_CANDIDATES, derive_seed, write_configs)
from .data import ROOT, load_development, seed_manifest
from .metrics import classification_metrics
from .model import FitResult, fit_mlp, predict_mlp
from .preprocess import build_preprocessor

RESULTS = ROOT / "results"


def _append_history(destination: list[dict], fit: FitResult, extra: dict) -> None:
    for row in fit.history:
        destination.append({**row, **extra})


def _warnings_rows(destination: list[dict], fit: FitResult, extra: dict) -> None:
    for message in fit.warnings:
        destination.append({**extra, "warning": message})


def _save_progress(search_rows, fold_rows, outer_rows, histories, warnings_rows) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search_rows).to_csv(RESULTS / "candidate_inner_cv_folds.csv", index=False)
    if search_rows:
        search_df = pd.DataFrame(search_rows)
        for method, filename in (("manual", "manual_search_results.csv"), ("random", "random_search_results.csv")):
            subset = search_df.loc[search_df.method == method]
            if not subset.empty:
                group_cols = ["stage", "outer_fold", "candidate_id"]
                grouped = subset.groupby(group_cols, dropna=False)
                summary = grouped.agg(
                    mean_ap=("inner_ap", "mean"), sd_ap=("inner_ap", "std"),
                    mean_fit_seconds=("fit_seconds", "mean"), mean_best_epoch=("best_epoch", "mean"),
                    n_inner_folds=("inner_ap", "count"),
                ).reset_index()
                cfg = subset.drop_duplicates("candidate_id").set_index("candidate_id")["hyperparameters_json"]
                summary["hyperparameters_json"] = summary.candidate_id.map(cfg)
                summary.to_csv(RESULTS / filename, index=False)
    pd.DataFrame(outer_rows).to_csv(RESULTS / "outer_cv_results.csv", index=False)
    pd.DataFrame(histories).to_csv(RESULTS / "training_history.csv", index=False)
    pd.DataFrame(warnings_rows, columns=["stage", "outer_fold", "inner_fold", "method", "candidate_id", "warning"]).to_csv(RESULTS / "training_warnings.csv", index=False)


def _fit_candidate(X_train, y_train, X_validation, candidate: dict, seed: int, context: dict,
                   histories: list[dict], warnings_out: list[dict]) -> tuple[np.ndarray, FitResult]:
    local = np.arange(len(y_train))
    fit_idx, monitor_idx = train_test_split(
        local, test_size=MONITOR_FRACTION, stratify=np.asarray(y_train), random_state=derive_seed(seed, "monitor-split")
    )
    result = fit_mlp(
        X_train.iloc[fit_idx], y_train.iloc[fit_idx], X_train.iloc[monitor_idx], y_train.iloc[monitor_idx],
        candidate, seed, context,
    )
    _append_history(histories, result, context)
    _warnings_rows(warnings_out, result, context)
    return predict_mlp(result, X_validation), result


def _evaluate_candidates(X_train, y_train, method: str, candidates: list[dict], folds,
                         stage: str, outer_fold: int | None, histories: list[dict], warnings_out: list[dict],
                         verbose: bool = True) -> tuple[list[dict], list[dict]]:
    fold_rows: list[dict] = []
    aggregate_rows: list[dict] = []
    for candidate in candidates:
        for inner_fold, (fit_local, validation_local) in enumerate(folds, start=1):
            X_inner_train = X_train.iloc[fit_local]
            y_inner_train = y_train.iloc[fit_local]
            X_inner_validation = X_train.iloc[validation_local]
            y_inner_validation = y_train.iloc[validation_local]
            seed_parts = ("nested", outer_fold, "inner", inner_fold, candidate["candidate_id"]) if outer_fold is not None else ("final-selection", "inner", inner_fold, candidate["candidate_id"])
            seed = derive_seed(*seed_parts)
            context = {"stage": stage, "outer_fold": outer_fold, "inner_fold": inner_fold,
                       "method": method, "candidate_id": candidate["candidate_id"]}
            started = time.perf_counter()
            probability, fit = _fit_candidate(X_inner_train, y_inner_train, X_inner_validation, candidate, seed,
                                              context, histories, warnings_out)
            ap = float(average_precision_score(y_inner_validation, probability))
            row = {
                **context, "inner_ap": ap, "fit_seconds": float(time.perf_counter() - started),
                "best_epoch": int(fit.metadata["best_epoch"]), "stopped_epoch": int(fit.metadata["stopped_epoch"]),
                "status": fit.metadata["status"], "seed": seed,
                "hyperparameters_json": json.dumps(candidate, sort_keys=True),
            }
            fold_rows.append(row)
            if verbose:
                outer_label = f"outer {outer_fold}/3" if outer_fold is not None else "final selection"
                print(f"  {outer_label}, {method} {candidate['candidate_id']}, inner {inner_fold}/3: AP={ap:.4f}; best epoch={fit.metadata['best_epoch']}", flush=True)
        rows = [row for row in fold_rows if row["candidate_id"] == candidate["candidate_id"]]
        aps = [r["inner_ap"] for r in rows[-CV_SPLITS:]]
        durations = [r["fit_seconds"] for r in rows[-CV_SPLITS:]]
        epochs = [r["best_epoch"] for r in rows[-CV_SPLITS:]]
        aggregate_rows.append({
            "stage": stage, "outer_fold": outer_fold, "method": method, "candidate_id": candidate["candidate_id"],
            "mean_ap": float(np.mean(aps)), "sd_ap": float(np.std(aps, ddof=1)),
            "mean_fit_seconds": float(np.mean(durations)), "total_fit_seconds": float(np.sum(durations)),
            "mean_best_epoch": float(np.mean(epochs)), "n_inner_folds": len(aps),
            "hyperparameters_json": json.dumps(candidate, sort_keys=True),
        })
    return fold_rows, aggregate_rows


def _fit_references(X_train, y_train, X_eval, seed: int) -> list[tuple[str, np.ndarray, float]]:
    output = []
    started = time.perf_counter()
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    dummy_probability = dummy.predict_proba(np.zeros((len(X_eval), 1)))[:, 1]
    output.append(("DummyClassifier", dummy_probability, time.perf_counter() - started))

    started = time.perf_counter()
    baseline_config = {"scaler": "standard", "clip_outliers": False}
    processor = build_preprocessor(X_train, baseline_config)
    train_x = processor.fit_transform(X_train)
    eval_x = processor.transform(X_eval)
    logistic = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        logistic.fit(train_x, y_train)
    if caught:
        for item in caught:
            print(f"  LogisticRegression warning: {item.message}", flush=True)
    logistic_probability = logistic.predict_proba(eval_x)[:, 1]
    output.append(("LogisticRegression", logistic_probability, time.perf_counter() - started))
    return output


def run_nested_cv(root: Path = ROOT) -> dict:
    """Run 3x3 nested CV; the independent test is never read by this function."""
    write_configs(root)
    RESULTS.mkdir(parents=True, exist_ok=True)
    X_dev, y_dev, _ = load_development(root)
    outer = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=derive_seed("outer-cv"))
    search_rows: list[dict] = []
    outer_rows: list[dict] = []
    histories: list[dict] = []
    warning_rows: list[dict] = []
    outer_splits = list(outer.split(np.zeros(len(y_dev)), y_dev.to_numpy()))
    for outer_fold, (outer_train_local, outer_validation_local) in enumerate(outer_splits, start=1):
        print(f"\nDış kat {outer_fold}/3 başladı.", flush=True)
        X_outer_train, y_outer_train = X_dev.iloc[outer_train_local], y_dev.iloc[outer_train_local]
        X_outer_val, y_outer_val = X_dev.iloc[outer_validation_local], y_dev.iloc[outer_validation_local]
        inner = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=derive_seed("inner-cv", outer_fold))
        folds = list(inner.split(np.zeros(len(y_outer_train)), y_outer_train.to_numpy()))
        fold_search_rows = []
        for method, candidates in (("manual", MANUAL_CANDIDATES), ("random", RANDOM_CANDIDATES)):
            fold_rows, aggregate = _evaluate_candidates(
                X_outer_train, y_outer_train, method, candidates, folds, "nested", outer_fold, histories, warning_rows,
            )
            search_rows.extend(fold_rows)
            fold_search_rows.extend(aggregate)
        fold_summary = pd.DataFrame(fold_search_rows)
        refit_configs = []
        for method in ("manual", "random"):
            method_rows = fold_summary.loc[fold_summary.method == method].sort_values(["mean_ap", "candidate_id"], ascending=[False, True], kind="stable")
            selected = next(candidate for candidate in (MANUAL_CANDIDATES if method == "manual" else RANDOM_CANDIDATES) if candidate["candidate_id"] == method_rows.iloc[0].candidate_id)
            seed = derive_seed("outer-refit", outer_fold, method, selected["candidate_id"])
            context = {"stage": "outer_refit", "outer_fold": outer_fold, "inner_fold": None, "method": method, "candidate_id": selected["candidate_id"]}
            started = time.perf_counter()
            probability, fit = _fit_candidate(X_outer_train, y_outer_train, X_outer_val, selected, seed, context, histories, warning_rows)
            metrics = classification_metrics(y_outer_val, probability)
            outer_rows.append({"outer_fold": outer_fold, "model": f"MLP_{method}", "selected_candidate": selected["candidate_id"],
                               "selection_mean_inner_ap": float(method_rows.iloc[0].mean_ap), "fit_seconds": float(time.perf_counter()-started),
                               "best_epoch": fit.metadata["best_epoch"], "stopped_epoch": fit.metadata["stopped_epoch"],
                               "parameter_count": fit.metadata["parameter_count"], **metrics})
        for model_name, probability, elapsed in _fit_references(
            X_outer_train, y_outer_train, X_outer_val, derive_seed("outer-reference", outer_fold)
        ):
            outer_rows.append({"outer_fold": outer_fold, "model": model_name, "selected_candidate": "fixed_reference",
                               "selection_mean_inner_ap": np.nan, "fit_seconds": elapsed, **classification_metrics(y_outer_val, probability)})
        _save_progress(search_rows, fold_search_rows, outer_rows, histories, warning_rows)
        print(f"Dış kat {outer_fold}/3 tamamlandı. Seçimler ve dış ölçümler kaydedildi.", flush=True)

    results = pd.DataFrame(outer_rows)
    metrics = ["average_precision", "roc_auc", "accuracy", "precision", "sensitivity", "specificity", "f1", "balanced_accuracy", "fit_seconds"]
    summary_rows = []
    for model_name, group in results.groupby("model", sort=False):
        row = {"model": model_name, "n_outer_folds": int(len(group))}
        for metric in metrics:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_sd"] = float(group[metric].std(ddof=1)) if len(group) > 1 else float("nan")
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(RESULTS / "outer_cv_summary.csv", index=False)
    pd.DataFrame(search_rows).to_csv(RESULTS / "candidate_inner_cv_folds.csv", index=False)
    pd.DataFrame(outer_rows).to_csv(RESULTS / "outer_cv_results.csv", index=False)
    (RESULTS / "seed_manifest.json").write_text(json.dumps(seed_manifest(), indent=2), encoding="utf-8")
    print("Nested CV tamamlandı; test kümesine erişilmedi.", flush=True)
    return {"outer_cv_rows": len(outer_rows), "candidate_fold_rows": len(search_rows)}


def run_final_selection(root: Path = ROOT) -> dict:
    """Repeat both candidate searches on all development data and preselect seeds."""
    write_configs(root)
    RESULTS.mkdir(parents=True, exist_ok=True)
    X_dev, y_dev, _ = load_development(root)
    splitter = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=derive_seed("final-inner-cv"))
    folds = list(splitter.split(np.zeros(len(y_dev)), y_dev.to_numpy()))
    fold_rows: list[dict] = []
    histories: list[dict] = []
    warning_rows: list[dict] = []
    agg_rows: list[dict] = []
    for method, candidates in (("manual", MANUAL_CANDIDATES), ("random", RANDOM_CANDIDATES)):
        row_set, aggregates = _evaluate_candidates(X_dev, y_dev, method, candidates, folds, "final_selection", None, histories, warning_rows)
        fold_rows.extend(row_set); agg_rows.extend(aggregates)
    pd.DataFrame(fold_rows).to_csv(RESULTS / "final_search_folds.csv", index=False)
    summary = pd.DataFrame(agg_rows)
    summary.to_csv(RESULTS / "final_search_results.csv", index=False)
    winners = {}
    for method in ("manual", "random"):
        winner = summary.loc[summary.method == method].sort_values(["mean_ap", "candidate_id"], ascending=[False, True], kind="stable").iloc[0]
        winners[method] = {"candidate_id": winner.candidate_id, "mean_ap": float(winner.mean_ap), "sd_ap": float(winner.sd_ap),
                           "mean_fit_seconds": float(winner.mean_fit_seconds), "mean_best_epoch": float(winner.mean_best_epoch),
                           "config": json.loads(winner.hyperparameters_json)}
    primary_method = max(["manual", "random"], key=lambda m: (winners[m]["mean_ap"], m == "manual"))
    seeds = [derive_seed("final-weights", i) for i in range(3)]
    selected = {
        "selection_rule": "Select the higher development inner-CV mean AP between the best manual and best random candidate; an exact tie is resolved in favor of manual search.",
        "primary_method": primary_method,
        "primary_candidate_id": winners[primary_method]["candidate_id"],
        "primary_config": winners[primary_method]["config"],
        "manual_winner": winners["manual"], "random_winner": winners["random"],
        "primary_inner_cv_mean_ap": winners[primary_method]["mean_ap"],
        "primary_inner_cv_sd_ap": winners[primary_method]["sd_ap"],
        "base_seed": BASE_SEED, "weight_initialization_seeds": seeds,
        "primary_seed": seeds[0], "monitor_split_seed": derive_seed("final-monitor-split"),
        "threshold": 0.5,
        "test_labels_accessed": False,
    }
    (RESULTS / "final_hyperparameters.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    hist_path = RESULTS / "training_history.csv"
    prior_history = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    pd.concat([prior_history, pd.DataFrame(histories)], ignore_index=True).to_csv(hist_path, index=False)
    warn_path = RESULTS / "training_warnings.csv"
    prior_warnings = pd.read_csv(warn_path) if warn_path.exists() else pd.DataFrame()
    new_warnings = pd.DataFrame(warning_rows, columns=["stage", "outer_fold", "inner_fold", "method", "candidate_id", "warning"])
    pd.concat([prior_warnings, new_warnings], ignore_index=True).to_csv(warn_path, index=False)
    config_map = {
        ("manual", candidate["candidate_id"]): candidate for candidate in MANUAL_CANDIDATES
    } | {
        ("random", candidate["candidate_id"]): candidate for candidate in RANDOM_CANDIDATES
    }
    runtime_rows = []
    for filename, source in (("candidate_inner_cv_folds.csv", "nested_inner_cv"), ("final_search_folds.csv", "final_inner_cv")):
        rows = pd.read_csv(RESULTS / filename)
        for row in rows.itertuples():
            config = config_map[(row.method, row.candidate_id)]
            runtime_rows.append({"method":row.method,"optimizer":config["optimizer"],"candidate_id":row.candidate_id,
                                 "source":source,"fit_seconds":float(row.fit_seconds),"best_epoch":int(row.best_epoch)})
    outer_results_path = RESULTS / "outer_cv_results.csv"
    if outer_results_path.exists():
        outer_results = pd.read_csv(outer_results_path)
        for row in outer_results.loc[outer_results.model.str.startswith("MLP_")].itertuples():
            method = "manual" if row.model == "MLP_manual" else "random"
            config = config_map[(method, row.selected_candidate)]
            runtime_rows.append({"method":method,"optimizer":config["optimizer"],"candidate_id":row.selected_candidate,
                                 "source":"outer_refit","fit_seconds":float(row.fit_seconds),"best_epoch":int(row.best_epoch)})
    runtime = pd.DataFrame(runtime_rows)
    runtime_summary = runtime.groupby(["method","optimizer"],as_index=False).agg(
        candidate_count=("candidate_id","nunique"),training_fits=("candidate_id","size"),
        total_fit_seconds=("fit_seconds","sum"),mean_fit_seconds=("fit_seconds","mean"),
        mean_best_epoch=("best_epoch","mean"),median_best_epoch=("best_epoch","median"),
    )
    runtime_summary.to_csv(RESULTS / "optimizer_runtime_summary.csv", index=False)
    print(f"Nihai geliştirme seçimi: {primary_method}/{selected['primary_candidate_id']} (mean AP={selected['primary_inner_cv_mean_ap']:.4f}); test etiketleri kullanılmadı.", flush=True)
    return selected
