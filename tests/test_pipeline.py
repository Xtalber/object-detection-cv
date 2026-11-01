"""Automated tests for Object Detection."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.preprocessing import prepare_data


def test_data_and_preprocessing():
    root = Path(__file__).resolve().parent.parent
    samples = load_data(root / "data" / "raw")
    assert len(samples) >= 50
    subset = prepare_data(samples, max_eval=5)
    assert len(subset) == 5


def test_metrics_report_exists():
    root = Path(__file__).resolve().parent.parent
    metrics_path = root / "reports" / "metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "best_model" in data["evaluation"]
