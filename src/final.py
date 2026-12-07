"""Final development fit, prediction lock, and separately gated test evaluation."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from .config import BOOTSTRAP_REPLICATES, derive_seed, write_configs
from .data import ROOT, get_test_labels_after_lock, load_development
from .experiment import _append_history, _fit_references
from .figures import plot_architecture, plot_nested_cv, plot_search_comparison, plot_training_history, plot_test_results
from .metrics import classification_metrics
from .model import FitResult, fit_mlp, predict_mlp
from .preprocess import build_preprocessor, learned_preprocessing_summary

RESULTS = ROOT / "results"
ARTIFACTS = ROOT / "artifacts"


def _code_fingerprint() -> dict:
    digest = hashlib.sha256()
    files = sorted((ROOT / "src").glob("*.py"))
    files += sorted((ROOT / "configs").glob("*.json"))
    files += [ROOT / name for name in ("01_eda.ipynb", "02_nested_cv.ipynb", "03_final_test.ipynb")]
    entries = {}
    for path in files:
        data = path.read_bytes()
        file_hash = hashlib.sha256(data).hexdigest()
        entries[str(path.relative_to(ROOT)).replace("\\", "/")] = file_hash
        digest.update(path.name.encode("utf-8")); digest.update(data)
    return {"sha256": digest.hexdigest(), "files": entries}


def lock_test_predictions(root: Path = ROOT) -> dict:
    """Train three preselected MLP seeds and baselines; never read test targets."""
    RESULTS.mkdir(parents=True, exist_ok=True); ARTIFACTS.mkdir(parents=True, exist_ok=True)
    model_dir = ARTIFACTS / "models"; model_dir.mkdir(parents=True, exist_ok=True)
    selected_path = RESULTS / "final_hyperparameters.json"
    if not selected_path.exists():
        raise FileNotFoundError("Run `python -m src.project select-final` before locking test predictions.")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    X_dev, y_dev, X_test = load_development(root)
    config = selected["primary_config"]
    fit_local, monitor_local = train_test_split(
        np.arange(len(y_dev)), test_size=0.15, stratify=y_dev.to_numpy(), random_state=selected["monitor_split_seed"]
    )
    locked = pd.DataFrame({"original_index": X_test.index.to_numpy(dtype=int)})
    meta_rows = []
    histories = []
    warnings_rows = []
    for seed_number, seed in enumerate(selected["weight_initialization_seeds"], start=1):
        run_id = f"final_model_seed_{seed_number}"
        context = {"stage":"final_model", "run_id":run_id, "outer_fold":None, "inner_fold":None,
                   "method":selected["primary_method"], "candidate_id":selected["primary_candidate_id"]}
        fit = fit_mlp(X_dev.iloc[fit_local], y_dev.iloc[fit_local], X_dev.iloc[monitor_local], y_dev.iloc[monitor_local], config, int(seed), context)
        probability = predict_mlp(fit, X_test)
        locked[f"mlp_seed_{seed_number}_probability"] = probability
        locked[f"mlp_seed_{seed_number}_prediction"] = (probability >= selected["threshold"]).astype(int)
        _append_history(histories, fit, context)
        for warning in fit.warnings:
            warnings_rows.append({**context, "warning":warning})
        checkpoint = model_dir / f"mlp_seed_{seed_number}.pt"
        torch.save({"state_dict":fit.model.state_dict(), "config":config, "n_input":fit.metadata["n_transformed_features"],
                    "seed":int(seed), "threshold":selected["threshold"]}, checkpoint)
        processor_path = model_dir / f"preprocessor_seed_{seed_number}.joblib"
        joblib.dump(fit.preprocessor, processor_path)
        meta_rows.append({
            "seed_number":seed_number, "seed":int(seed), "run_id":run_id, "model_file":str(checkpoint.relative_to(root)).replace("\\","/"),
            "preprocessor_file":str(processor_path.relative_to(root)).replace("\\","/"), **fit.metadata,
            "config":config, "learned_preprocessing":learned_preprocessing_summary(fit.preprocessor),
        })
        print(f"Kilit tahminleri: MLP seed {seed_number}/3 tamamlandı; test etiketi okunmadı.", flush=True)

    reference_config = {"scaler":"standard", "clip_outliers":False}
    ref_processor = build_preprocessor(X_dev, reference_config)
    dev_processed = ref_processor.fit_transform(X_dev)
    test_processed = ref_processor.transform(X_test)
    logistic = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000, random_state=derive_seed("final-logistic"))
    logistic.fit(dev_processed, y_dev)
    logistic_probability = logistic.predict_proba(test_processed)[:,1]
    dummy = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(y_dev),1)), y_dev)
    dummy_probability = dummy.predict_proba(np.zeros((len(X_test),1)))[:,1]
    locked["logistic_probability"] = logistic_probability
    locked["logistic_prediction"] = (logistic_probability >= selected["threshold"]).astype(int)
    locked["dummy_probability"] = dummy_probability
    locked["dummy_prediction"] = (dummy_probability >= selected["threshold"]).astype(int)
    predictions_path = RESULTS / "test_predictions_locked.csv"
    locked.to_csv(predictions_path, index=False, float_format="%.12g")
    if "y" in locked.columns or "target" in locked.columns:
        raise AssertionError("Locked predictions must not contain a target column.")
    prediction_hash = hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    lock_manifest = {
        "prediction_file":"results/test_predictions_locked.csv", "prediction_sha256":prediction_hash,
        "row_count":int(len(locked)), "target_column_present":False,
        "primary_method":selected["primary_method"], "primary_candidate_id":selected["primary_candidate_id"],
        "primary_seed":selected["primary_seed"], "weight_initialization_seeds":selected["weight_initialization_seeds"],
        "threshold":selected["threshold"], "code_fingerprint":_code_fingerprint(),
        "test_labels_accessed":False,
    }
    (RESULTS / "lock_manifest.json").write_text(json.dumps(lock_manifest, indent=2), encoding="utf-8")
    (RESULTS / "final_model_metadata.json").write_text(json.dumps({"selected":selected,"models":meta_rows},indent=2,ensure_ascii=False),encoding="utf-8")
    hist_path = RESULTS / "training_history.csv"
    existing = pd.read_csv(hist_path) if hist_path.exists() else pd.DataFrame()
    pd.concat([existing,pd.DataFrame(histories)],ignore_index=True).to_csv(hist_path,index=False)
    warn_path = RESULTS / "training_warnings.csv"
    existing_warn = pd.read_csv(warn_path) if warn_path.exists() else pd.DataFrame()
    pd.concat([existing_warn,pd.DataFrame(warnings_rows)],ignore_index=True).to_csv(warn_path,index=False)
    ref_processor_path=model_dir/"logistic_preprocessor.joblib"; joblib.dump(ref_processor,ref_processor_path)
    model_meta={"logistic":{"C":1.0,"solver":"lbfgs","max_iter":2000,"scaler":"StandardScaler","threshold":0.5},
                "dummy":{"strategy":"most_frequent","threshold":0.5}}
    (model_dir/"reference_models.json").write_text(json.dumps(model_meta,indent=2),encoding="utf-8")

    plot_search_comparison()
    plot_nested_cv()
    n_input=meta_rows[0]["n_transformed_features"]
    plot_architecture(config,n_input,meta_rows[0]["parameter_count"])
    plot_training_history(hist_path,int(selected["primary_seed"]))
    print(f"Etiketsiz test tahminleri kilitlendi: {len(locked)} satır; SHA-256={prediction_hash}",flush=True)
    return lock_manifest


def _require_committed_lock(root: Path) -> tuple[str, pd.DataFrame]:
    predictions_path=RESULTS/"test_predictions_locked.csv"
    if not predictions_path.exists():
        raise FileNotFoundError("Locked predictions do not exist. Run lock-test and commit/push them first.")
    predictions=pd.read_csv(predictions_path)
    if "y" in predictions.columns or "target" in predictions.columns:
        raise RuntimeError("The prediction lock contains labels; test evaluation is blocked.")
    head=subprocess.run(["git","rev-parse","HEAD"],cwd=root,text=True,capture_output=True,check=True).stdout.strip()
    committed=subprocess.run(["git","show",f"{head}:results/test_predictions_locked.csv"],cwd=root,capture_output=True)
    if committed.returncode!=0:
        raise RuntimeError("The locked prediction file is not committed. Commit and push it before reading test labels.")
    normalize_lines = lambda data: data.replace(b"\r\n", b"\n")
    committed_hash=hashlib.sha256(normalize_lines(committed.stdout)).hexdigest()
    working_hash=hashlib.sha256(normalize_lines(predictions_path.read_bytes())).hexdigest()
    if committed_hash!=working_hash:
        raise RuntimeError("The committed lock differs from the working predictions file.")
    prior_metrics=subprocess.run(["git","cat-file","-e",f"{head}:results/test_metrics.csv"],cwd=root,capture_output=True)
    if prior_metrics.returncode==0:
        raise RuntimeError("This commit already contains test metrics; create the lock-only commit before evaluation.")
    manifest=json.loads((RESULTS/"lock_manifest.json").read_text(encoding="utf-8"))
    raw_working_hash=hashlib.sha256(predictions_path.read_bytes()).hexdigest()
    expected=manifest["prediction_sha256"]
    if expected not in {working_hash, raw_working_hash}:
        raise RuntimeError("Lock manifest hash does not match the committed prediction file.")
    return head,predictions


def evaluate_locked_test(root: Path = ROOT) -> dict:
    """Open test labels only after verifying the prediction-only Git commit."""
    lock_commit,predictions=_require_committed_lock(root)
    y_true,X_test=get_test_labels_after_lock(root)
    selected=json.loads((RESULTS/"final_hyperparameters.json").read_text(encoding="utf-8"))
    rows=[]
    for seed_number in (1,2,3):
        col=f"mlp_seed_{seed_number}_probability"
        rows.append({"model":f"MLP seed {seed_number}","family":"MLP","seed_number":seed_number,
                     **classification_metrics(y_true,predictions[col].to_numpy(),selected["threshold"])})
    rows.append({"model":"Logistic Regression","family":"reference","seed_number":None,
                 **classification_metrics(y_true,predictions.logistic_probability.to_numpy(),selected["threshold"])})
    rows.append({"model":"DummyClassifier","family":"reference","seed_number":None,
                 **classification_metrics(y_true,predictions.dummy_probability.to_numpy(),selected["threshold"])})
    metrics=pd.DataFrame(rows)
    metrics.to_csv(RESULTS/"test_metrics.csv",index=False)
    mlp=metrics.loc[metrics.family=="MLP"]
    metric_names=["average_precision","roc_auc","accuracy","precision","sensitivity","specificity","f1","balanced_accuracy"]
    stability=[]
    for metric in metric_names:
        stability.append({"metric":metric,"n_seeds":3,"mean":float(mlp[metric].mean()),"sd":float(mlp[metric].std(ddof=1))})
    pd.DataFrame(stability).to_csv(RESULTS/"seed_stability_summary.csv",index=False)
    mlp[["model","seed_number",*metric_names]].to_csv(RESULTS/"seed_stability_results.csv",index=False)

    probability=predictions["mlp_seed_1_probability"].to_numpy()
    rng=np.random.default_rng(derive_seed("test-bootstrap"))
    bootstrap_values={"roc_auc":[],"average_precision":[],"f1":[]}
    attempts=0
    while min(len(v) for v in bootstrap_values.values())<BOOTSTRAP_REPLICATES:
        attempts+=1
        sample=rng.integers(0,len(y_true),size=len(y_true))
        yb=y_true[sample]
        if np.unique(yb).size<2:
            continue
        pb=probability[sample]
        metrics_b=classification_metrics(yb,pb,0.5)
        for name in bootstrap_values:
            bootstrap_values[name].append(metrics_b[name])
    bootstrap_rows=[]
    observed=classification_metrics(y_true,probability,0.5)
    for name,values in bootstrap_values.items():
        lower,upper=np.quantile(values,[0.025,0.975])
        bootstrap_rows.append({"metric":name,"observed":observed[name],"ci_95_lower":float(lower),"ci_95_upper":float(upper),
                              "bootstrap_replicates":BOOTSTRAP_REPLICATES,"valid_replicates":len(values),"attempts":attempts,
                              "method":"percentile bootstrap; resample test rows with replacement; both classes required"})
    pd.DataFrame(bootstrap_rows).to_csv(RESULTS/"test_bootstrap_ci.csv",index=False)

    threshold=selected["threshold"]
    predicted=(probability>=threshold).astype(int)
    err_type=np.where((predicted==1)&(y_true==0),"false_positive",np.where((predicted==0)&(y_true==1),"false_negative",np.where(predicted==1,"true_positive","true_negative")))
    errors=X_test.copy()
    errors.insert(0,"original_index",predictions.original_index.to_numpy(dtype=int))
    errors["y_true"]=y_true; errors["probability"]=probability; errors["prediction"]=predicted; errors["error_type"]=err_type
    errors.loc[errors.error_type=="false_positive"].to_csv(RESULTS/"false_positive_cases.csv",index=False)
    errors.loc[errors.error_type=="false_negative"].to_csv(RESULTS/"false_negative_cases.csv",index=False)
    errors["count"]=1
    errors.groupby("error_type",as_index=False).agg(count=("count","sum"),mean_probability=("probability","mean"),mean_age=("age","mean"),mean_campaign=("campaign","mean")).to_csv(RESULTS/"test_error_profile.csv",index=False)
    pd.crosstab(errors["error_type"],errors["job"],normalize="index").to_csv(RESULTS/"test_error_job_distribution.csv")
    plot_test_results(predictions,y_true)
    lock_manifest=json.loads((RESULTS/"lock_manifest.json").read_text(encoding="utf-8"))
    lock_manifest["lock_commit"] = lock_commit
    lock_manifest["test_labels_first_accessed_after_commit"] = lock_commit
    (RESULTS/"lock_manifest.json").write_text(json.dumps(lock_manifest,indent=2),encoding="utf-8")
    summary={"lock_commit":lock_commit,"test_rows":int(len(y_true)),"primary_seed":int(selected["primary_seed"]),
             "primary_metrics":observed,"bootstrap_attempts":attempts,"bootstrap_replicates":BOOTSTRAP_REPLICATES}
    print(f"Bağımsız test değerlendirildi. Lock commit: {lock_commit}; birincil AP={observed['average_precision']:.4f}.",flush=True)
    return summary
