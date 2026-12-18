"""The report of a trained model: its results, saved next to it so that showing them loads no model.

Training writes it. A model downloaded or trained before reports existed has none: download.py
measures it, or this command does.

Usage: uv run scripts/report.py classic bert
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import prepare_data
from evaluation import COVERAGE_TARGET, PRECISION_TARGETS, Metrics, evaluate, threshold_curve
from paths import MODEL_FILES
from suggestion import TrainedModel


def report_file(key: str) -> Path:
    return MODEL_FILES[key].with_suffix(".report.json")


def write_report(key: str, model: TrainedModel) -> None:
    """Measure the saved model on validation and test, and save the results with what training recorded."""
    if not prepare_data.POSTS_FILE.exists():  # a downloaded model: the split was never prepared
        prepare_data.prepare()
    metrics = {}
    for split in ("validation", "test"):
        titles, true_tags = prepare_data.load_split(split)
        scores = model.score(titles)
        metrics[split] = _without_nan(evaluate(scores, true_tags, model.tag_vocabulary, model.confidence_threshold))
        if split == "validation":
            curve = threshold_curve(scores, true_tags, model.tag_vocabulary)
    report = {
        "model_bytes": MODEL_FILES[key].stat().st_size,  # tells whose results these are
        "name": model.name,
        "threshold": model.confidence_threshold,
        "tags": len(model.tag_vocabulary),
        "targets": {"precision": PRECISION_TARGETS[key], "coverage": COVERAGE_TARGET},
        "metrics": metrics,
        "threshold_curve": curve,
        "training": model.training_report,
    }
    path = report_file(key)
    staging = path.with_name(path.name + ".part")
    staging.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    staging.replace(path)


def read_report(key: str) -> dict | None:
    """The report of the saved model; None without a report, or when the model was replaced since."""
    path = report_file(key)
    try:
        model = MODEL_FILES[key].stat()
        if path.stat().st_mtime < model.st_mtime:
            return None
        report = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    return report if report["model_bytes"] == model.st_size else None


def _without_nan(metrics: Metrics) -> dict:
    """JSON has no NaN: a precision without any suggested Tag is None."""
    return {name: None if value != value else value for name, value in asdict(metrics).items()}


def main() -> None:
    from predict import MODELS  # here only: the training scripts it imports also import this file

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", choices=list(MODELS))
    for key in parser.parse_args().models:
        write_report(key, MODELS[key]())
        print(f"{key}: results saved to {report_file(key)}", flush=True)


if __name__ == "__main__":
    main()
