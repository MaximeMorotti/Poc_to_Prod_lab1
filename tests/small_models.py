"""Two tiny models saved in the real file formats, so that the API loads them as it does the real ones."""

import joblib
import numpy as np

import paths
import prepare_data
from light_bert import save_light_bert
from predict import MODELS
from report import write_report
from train_classic import build_pipeline

TAGS = ["c#", "python"]
TITLES = [f"{word} question {i}" for i in range(6) for word in ("csharp", "pandas")]
TRUE_TAGS = [TAGS[i % 2] for i in range(len(TITLES))]


def save_small_classic(confidence_threshold: float = 0.5, day: str = "2026-12-01") -> None:
    pipeline = build_pipeline()
    pipeline.fit(TITLES, np.array([[tag == t for t in TAGS] for tag in TRUE_TAGS], dtype=int))
    joblib.dump(
        {
            "pipeline": pipeline,
            "tag_vocabulary": TAGS,
            "confidence_threshold": confidence_threshold,
            "training_report": training(day),
        },
        paths.MODEL_FILES["classic"],
    )


def save_small_bert(**training_results) -> None:
    rng, width = np.random.default_rng(0), 4
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "csharp", "pandas", "question"]
    weights = {"words": rng.normal(size=(len(vocabulary), width)), "positions": rng.normal(size=(64, width))}
    for name in ("query", "key", "value", "attention", "up", "down"):
        weights[f"layer0.{name}.weight"] = rng.normal(size=(width, width))
        weights[f"layer0.{name}.bias"] = np.zeros(width)
    for name in ("embeddings.norm", "layer0.norm1", "layer0.norm2"):
        weights[f"{name}.weight"], weights[f"{name}.bias"] = np.ones(width), np.zeros(width)
    weights["head.weight"], weights["head.bias"] = rng.normal(size=(width, len(TAGS))), np.zeros(len(TAGS))
    settings = {
        "n_layers": 1, "n_heads": 2, "vocabulary": vocabulary, "tag_vocabulary": TAGS,
        "confidence_threshold": 0.4,
        "training_report": {**training("2026-12-18"), "numpy_drift": 0.001, **training_results},
    }
    save_light_bert(paths.MODEL_FILES["bert"], weights, settings)


def training(day: str) -> dict:
    return {"trained_at": f"{day}T10:00:00+01:00", "seconds": 1.0, "train_posts": 12, "tags": 2, "hardware": "CPU", "settings": {}}


def save_small_posts() -> None:
    rows = [f"{i},{title},{tag},{split}" for split in ("validation", "test") for i, (title, tag) in enumerate(zip(TITLES, TRUE_TAGS))]
    prepare_data.POSTS_FILE.write_text("\n".join(["post_id,title,tags,split", *rows]), encoding="utf-8")


def write_reports() -> None:
    for key in paths.MODEL_FILES:
        write_report(key, MODELS[key]())
