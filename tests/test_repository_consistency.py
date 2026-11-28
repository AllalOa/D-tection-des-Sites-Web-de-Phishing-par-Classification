import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_readme_experiment_rows_match_metadata_and_metric_csvs():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    labels = {
        "A": "A",
        "B": "B",
        "B_prime": "B′",
        "C": "C",
        "D": "D",
    }

    for experiment, label in labels.items():
        metadata = json.loads(
            (ROOT / "models" / f"model_metadata_{experiment}.json").read_text(encoding="utf-8")
        )
        with (ROOT / "reports" / "tables" / f"test_metrics_{experiment}.csv").open(
            encoding="utf-8", newline=""
        ) as file:
            metrics = next(
                row for row in csv.DictReader(file) if row["model"] == "RandomForest"
            )
        row = next(
            line for line in readme.splitlines()
            if line.startswith(f"| **Exp. {label}** |")
        )
        cells = [cell.strip() for cell in row.strip().strip("|").split("|")]

        assert cells[1].replace("*", "").startswith(str(len(metadata["feature_cols"])))
        assert cells[3].replace("*", "") == f"{float(metrics['f1']):.4f}"
        assert cells[4].replace("*", "") == f"{float(metrics['pr_auc']):.4f}"
        assert f"{metadata['best_params']['n_estimators']} arbres" in cells[5]


def test_readme_documents_external_validation_and_license_status():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "aucune validation indépendante ou temporelle" in readme
    assert "aucune licence de réutilisation n'est déclarée" in readme
