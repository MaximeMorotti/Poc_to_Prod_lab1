"""Classic Model: TF-IDF word 1-2-grams + character 3-5-grams, one-vs-rest logistic regression.

Trains on the train split, tunes the Confidence Threshold on the validation split to reach
the Precision Target, and saves the model with its Confidence Threshold and Tag Vocabulary.

Usage: uv run scripts/train_classic.py
"""

import time
from datetime import datetime

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MultiLabelBinarizer

from evaluation import PRECISION_TARGET, tune_confidence_threshold
from paths import CLASSIC_MODEL_FILE, ROOT
from prepare_data import load_split, load_tag_vocabulary
from suggestion import TrainedModel

# Words may contain and start with symbols used by Tags (c#, c++, .net, asp.net-mvc),
# but a trailing sentence dot is not part of the word.
WORD_PATTERN = r"\.?\w[\w#+.\-]*[\w#+]|\.?\w"


def build_pipeline():
    features = make_union(
        TfidfVectorizer(analyzer="word", token_pattern=WORD_PATTERN, ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2),
    )
    # Balanced class weights: rare Tags get confident scores more often (+6 points of validation
    # Coverage at the Precision Target; C between 10 and 100 makes no real difference).
    classifier = OneVsRestClassifier(LogisticRegression(C=10, solver="liblinear", class_weight="balanced"))
    return make_pipeline(features, classifier)


def classic_scores(model: dict, titles: list[str]) -> np.ndarray:
    """One probability per Tag in the model's Tag Vocabulary, for each Title."""
    return model["pipeline"].predict_proba(titles)


def load_classic_model() -> TrainedModel:
    if not CLASSIC_MODEL_FILE.exists():
        raise SystemExit(f"{CLASSIC_MODEL_FILE.relative_to(ROOT)} not found: run `uv run scripts/train_classic.py` first")
    model = joblib.load(CLASSIC_MODEL_FILE)
    return TrainedModel(
        name="Classic Model",
        tag_vocabulary=model["tag_vocabulary"],
        confidence_threshold=model["confidence_threshold"],
        score=lambda titles: classic_scores(model, titles),
        training_report=model.get("training_report"),
    )


def train() -> None:
    tag_vocabulary = load_tag_vocabulary()
    train_titles, train_tags = load_split("train")
    tag_matrix = MultiLabelBinarizer(classes=tag_vocabulary).fit_transform(train_tags)

    pipeline = build_pipeline()
    started = time.perf_counter()
    print(f"Training the Classic Model on {len(train_titles)} Posts, {len(tag_vocabulary)} Tags...")
    pipeline.fit(train_titles, tag_matrix)
    model = {"pipeline": pipeline, "tag_vocabulary": tag_vocabulary}

    validation_titles, validation_tags = load_split("validation")
    model["confidence_threshold"] = tune_confidence_threshold(
        classic_scores(model, validation_titles), validation_tags, tag_vocabulary
    )
    print(
        f"Confidence Threshold (lowest reaching {PRECISION_TARGET:.0%} precision on validation): "
        f"{model['confidence_threshold']:.4f}"
    )

    classifier = pipeline[-1].estimator
    model["training_report"] = {
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - started, 1),
        "train_posts": len(train_titles),
        "tags": len(tag_vocabulary),
        "hardware": "CPU",
        "settings": {
            "features": "TF-IDF word 1-2-grams + char 3-5-grams",
            "classifier": "one-vs-rest logistic regression",
            "C": classifier.C,
            "class_weight": classifier.class_weight,
        },
    }

    CLASSIC_MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(model, CLASSIC_MODEL_FILE)
    print(f"Saved {CLASSIC_MODEL_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    train()
