"""Regenerate the three lightweight, runnable course-delivery notebooks."""
from __future__ import annotations

import nbformat as nbf


def _write(filename, title, cells):
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {"display_name":"Python 3", "language":"python", "name":"python3"},
        "language_info": {"name":"python", "version":"3.10+"},
    }
    notebook.cells = [nbf.v4.new_markdown_cell(f"# {title}\n\nBu notebook'u depo kök klasöründe çalıştırın. Tablolar, şekiller ve raporlar aynı depo kodundan üretilir.")]
    for kind, source in cells:
        notebook.cells.append(nbf.v4.new_markdown_cell(source) if kind == "md" else nbf.v4.new_code_cell(source))
    nbf.write(notebook, filename)


def build_notebooks(root="."):
    from pathlib import Path
    path = Path(root)
    _write(path / "01_eda.ipynb", "UCI Bank Marketing: geliştirme kümesinde EDA", [
        ("md", "## Sabitlenen veri ve split\n\nYalnızca `bank-additional.csv` yüklenir. `duration` önceden belirlenmiş kararla çıkarılır. Split manifestinde test hedefleri satır düzeyinde tutulmaz."),
        ("code", "from src.project import prepare_split\nprepare_split()"),
        ("code", "from src.eda import run_eda\neda = run_eda()\neda"),
        ("code", "import pandas as pd\npd.read_csv('results/eda/class_distribution.csv')"),
        ("code", "from IPython.display import display, Image\ndisplay(Image('figures/figure2_class_distribution.png'))\ndisplay(Image('figures/figure3_numeric_histograms.png'))\ndisplay(Image('figures/figure5_numeric_correlation.png'))"),
        ("md", "## Önceden belirlenen hipotezler\n\n`configs/hypotheses.md` içindeki hipotezler M1-M6 ve R1-R6 aramalarından önce kaydedilmiştir. EDA yalnızca geliştirme kümesini kullanır."),
        ("code", "from pathlib import Path\nprint(Path('configs/hypotheses.md').read_text(encoding='utf-8'))"),
    ])
    _write(path / "02_nested_cv.ipynb", "MLP: nested CV ve geliştirme seçimi", [
        ("md", "## Deney düzeni\n\nHer dış katta 3 iç kat; her iç eğitimde fit/izleme ayrımı. Ön işleme yalnızca fit alt kümesinde öğrenilir. Aynı katlar M1-M6 ve R1-R6 için kullanılır; AP seçim metriğidir."),
        ("code", "from src.experiment import run_nested_cv\nnested_summary = run_nested_cv()\nnested_summary"),
        ("code", "import pandas as pd\npd.read_csv('results/outer_cv_summary.csv')"),
        ("code", "from src.experiment import run_final_selection\nselected = run_final_selection()\nselected"),
        ("code", "from src.final import lock_test_predictions\nlock = lock_test_predictions()\nlock"),
        ("code", "predictions = pd.read_csv('results/test_predictions_locked.csv')\nassert 'y' not in predictions.columns\npredictions.head()"),
        ("md", "## Zorunlu sıra\n\nBu notebook burada biter. `results/test_predictions_locked.csv` dosyasını ve ilgili kodu ayrı commit ile GitHub'a gönderip push edin. Bundan önce test metriklerini açmayın. Ardından `03_final_test.ipynb` notebook'unu çalıştırın."),
    ])
    _write(path / "03_final_test.ipynb", "Kilitlenmiş bağımsız test değerlendirmesi", [
        ("md", "## Test kapısı\n\nAşağıdaki fonksiyon, etiket okumadan önce `test_predictions_locked.csv` dosyasının değiştirilmemiş bir Git commit'inde bulunduğunu ve aynı commit'te test metriği olmadığını doğrular. Ön koşul sağlanmazsa durur."),
        ("code", "from src.final import evaluate_locked_test\nfinal_test = evaluate_locked_test()\nfinal_test"),
        ("code", "import pandas as pd\npd.read_csv('results/test_metrics.csv')"),
        ("code", "pd.read_csv('results/test_bootstrap_ci.csv')"),
        ("code", "pd.read_csv('results/seed_stability_summary.csv')"),
        ("code", "from IPython.display import display, Image\ndisplay(Image('figures/figure11_test_confusion_matrices.png'))\ndisplay(Image('figures/figure12_test_roc_pr.png'))"),
        ("code", "from src.report import build_report\nbuild_report()"),
        ("md", "## Yorum sınırı\n\nTest sonuçları model, ön işleme, eşik veya seed seçmek için kullanılmaz. Rapor, test ölçümünü nested-CV ve geliştirme iç-CV bulgularından ayrı sunar."),
    ])


if __name__ == "__main__":
    build_notebooks()
