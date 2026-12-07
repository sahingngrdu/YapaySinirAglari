"""Command-line entry points for the reproducible course project."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib
import numpy
import pandas
import sklearn
import torch

from .config import BASE_SEED, write_configs
from .data import ROOT, create_split_manifest, read_source, seed_manifest
from .notebook_builder import build_notebooks


def prepare_split() -> None:
    frame = read_source()
    manifest = create_split_manifest(ROOT, frame, force=True)
    (ROOT / "configs").mkdir(exist_ok=True)
    write_configs(ROOT)
    build_notebooks(ROOT)
    (ROOT / "results" / "seed_manifest.json").write_text(json.dumps(seed_manifest(), indent=2), encoding="utf-8")
    write_software_versions()
    dev = manifest.loc[manifest.partition == "development"].iloc[0]
    test = manifest.loc[manifest.partition == "independent_test"].iloc[0]
    print(f"Bölme sabitlendi: geliştirme n={int(dev.partition_size)}, pozitif oran={dev.positive_rate:.3%}; bağımsız test n={int(test.partition_size)}, pozitif oran={test.positive_rate:.3%}.")
    print("dataset_split.csv hedef etiketi içermez; toplam sınıf oranları bölüm bazında kaydedilmiştir.")


def write_software_versions() -> None:
    rows = [
        {"component": "Python", "version": platform.python_version(), "detail": platform.platform()},
        {"component": "NumPy", "version": numpy.__version__, "detail": ""},
        {"component": "pandas", "version": pandas.__version__, "detail": ""},
        {"component": "scikit-learn", "version": sklearn.__version__, "detail": ""},
        {"component": "PyTorch", "version": torch.__version__, "detail": f"training_device=cpu; bundled_cuda={torch.version.cuda}"},
        {"component": "Matplotlib", "version": matplotlib.__version__, "detail": ""},
        {"component": "CPU", "version": platform.processor() or "not reported by Python", "detail": ""},
    ]
    path = ROOT / "results" / "software_versions.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pandas.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="UCI Bank Marketing MLP midterm project")
    parser.add_argument("command", choices=["prepare-split", "eda", "nested-cv", "select-final", "lock-test", "evaluate-test", "report", "run-development"])
    args = parser.parse_args()
    if args.command == "prepare-split":
        prepare_split()
    elif args.command == "eda":
        from .eda import run_eda
        run_eda()
    elif args.command == "nested-cv":
        from .experiment import run_nested_cv
        run_nested_cv()
    elif args.command == "select-final":
        from .experiment import run_final_selection
        run_final_selection()
    elif args.command == "lock-test":
        from .final import lock_test_predictions
        lock_test_predictions()
    elif args.command == "evaluate-test":
        from .final import evaluate_locked_test
        evaluate_locked_test()
    elif args.command == "report":
        from .report import build_report
        build_report()
    elif args.command == "run-development":
        prepare_split()
        from .eda import run_eda
        from .experiment import run_nested_cv, run_final_selection
        from .final import lock_test_predictions
        run_eda(); run_nested_cv(); run_final_selection(); lock_test_predictions()
        print("Tahminler kilitlendi. Test etiketlerini açmadan önce bu sürümü ayrı commit edip GitHub'a gönderin.")


if __name__ == "__main__":
    main()
