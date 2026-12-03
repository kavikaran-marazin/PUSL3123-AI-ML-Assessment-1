"""Lightweight repository checks; these tests never download data or train models."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_four_notebooks_are_valid_json():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 4
    for notebook in notebooks:
        payload = json.loads(notebook.read_text(encoding="utf-8"))
        assert payload["nbformat"] >= 4
        assert isinstance(payload["cells"], list)


def test_exercise_four_completed_run_is_complete():
    runs_root = ROOT / "exercise_4" / "results" / "runs"
    completed = sorted(runs_root.glob("*/run_complete.json"))
    assert completed, "No completed Exercise 4 run is present"

    marker_path = completed[-1]
    run_dir = marker_path.parent
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    histories = json.loads(
        (run_dir / "experiment_histories.json").read_text(encoding="utf-8")
    )

    expected_keys = [
        "width_narrow",
        "width_medium",
        "width_wide",
        "depth_2",
        "depth_3",
        "depth_4",
    ]
    assert marker["run_id"] == run_dir.name
    assert marker["validated_experiment_count"] == 6
    assert list(histories) == expected_keys
    assert len(manifest["experiments"]) == 6

    for experiment in manifest["experiments"]:
        key = experiment["config"]["key"]
        assert (run_dir / experiment["checkpoint"]).is_file()
        result_path = run_dir / experiment["result"]
        assert result_path.is_file()
        individual = json.loads(result_path.read_text(encoding="utf-8"))
        assert individual == histories[key]

    for relative_path in manifest["artifacts"]["graphs"]:
        assert (run_dir / relative_path).is_file()


def test_exercise_four_csv_contains_six_unique_experiments():
    runs_root = ROOT / "exercise_4" / "results" / "runs"
    completed = sorted(runs_root.glob("*/run_complete.json"))
    run_dir = completed[-1].parent
    with (run_dir / "exercise_4_comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 6
    names = [row["Experiment"] for row in rows]
    assert len(names) == len(set(names))
    required_columns = {
        "Experiment",
        "Parameters",
        "Final Train Loss",
        "Final Val Loss",
        "Final Train Acc (%)",
        "Final Val Acc (%)",
        "Best Val Acc (%)",
        "Test Acc (%)",
        "Test Loss",
        "Generalisation Gap (%)",
        "Train Time (s)",
    }
    assert required_columns.issubset(rows[0])
