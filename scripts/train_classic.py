"""Classic Model: TF-IDF words + character 2-4-grams, one-vs-rest linear SVM with calibrated scores.

Trains on the train split, tunes the Confidence Threshold on the validation split to reach
the Precision Target, and saves the model with its Confidence Threshold and Tag Vocabulary, then
the report of its results (report.py).

Usage: uv run scripts/train_classic.py
"""

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from evaluation import PRECISION_TARGET, tune_confidence_threshold
from paths import MODEL_FILES, MODEL_NAMES
from prepare_data import load_split, load_tag_vocabulary
from report import write_report
from suggestion import TrainedModel

# Words may contain and start with symbols used by Tags (c#, c++, .net, asp.net-mvc),
# but a trailing sentence dot is not part of the word.
WORD_PATTERN = r"\.?\w[\w#+.\-]*[\w#+]|\.?\w"


def build_pipeline():
    # Chosen by a search on the new dataset (issue #9), scored by validation Coverage at the
    # Precision Target: 45.7% against 37.6% for the former word 1-2-grams + char 3-5-grams with a
    # logistic regression (C=10, balanced). Character 2-4-grams beat 3-5 on every setting tried.
    # float32 features, to match the float32 coefficients saved by train(): otherwise every
    # scoring call upcasts the whole coefficient matrix to float64.
    features = make_union(
        TfidfVectorizer(analyzer="word", token_pattern=WORD_PATTERN, sublinear_tf=True, dtype=np.float32),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=2, dtype=np.float32),
    )
    # A linear SVM gives margins, not probabilities: sigmoid calibration (3-fold) turns them into
    # scores between 0 and 1, so a Confidence Threshold means the same thing as for other models.
    svm = LinearSVC(C=1, class_weight="balanced")
    classifier = OneVsRestClassifier(CalibratedClassifierCV(svm, cv=3, method="sigmoid"))
    return make_pipeline(features, classifier)


def calibrated_folds(pipeline) -> list | None:
    """Every fitted (SVM, sigmoid calibrator) fold of the pipeline, Tag by Tag, or None when the
    pipeline has another shape: a former model, or a Tag no train Post carries (a constant)."""
    tags = pipeline[-1].estimators_
    if not all(isinstance(tag, CalibratedClassifierCV) for tag in tags):
        return None
    return [fold for tag in tags for fold in tag.calibrated_classifiers_]


def classic_scorer(pipeline) -> Callable[[list[str]], np.ndarray]:
    """A function giving one probability per Tag in the model's Tag Vocabulary, for each Title.

    Same scores as pipeline.predict_proba, computed in one matrix product: predict_proba calls
    every Tag's calibrated SVM of every fold in turn (about 560 calls, 300 ms per request), while
    stacking their coefficients takes a few ms. Each fold's score is sigmoid(-(a * margin + b)),
    and a Tag's score is the mean over its folds, as in CalibratedClassifierCV. Pipelines of
    another shape (a former model, a Tag no train Post carries) fall back to predict_proba.
    """
    folds = calibrated_folds(pipeline)
    if folds is None:
        return pipeline.predict_proba
    features, n_tags = pipeline[0], len(pipeline[-1].estimators_)
    n_folds = len(folds) // n_tags
    coef = np.vstack([fold.estimator.coef_ for fold in folds]).T  # features x (Tags * folds)
    intercept = np.array([fold.estimator.intercept_[0] for fold in folds], dtype=coef.dtype)
    a = np.array([fold.calibrators[0].a_ for fold in folds])
    b = np.array([fold.calibrators[0].b_ for fold in folds])

    def score(titles: list[str]) -> np.ndarray:
        margins = np.asarray(features.transform(titles) @ coef) + intercept
        return expit(-(a * margins + b)).reshape(len(titles), n_tags, n_folds).mean(axis=2)

    return score


def load_classic_model(path: Path | None = None) -> TrainedModel:
    """The model saved in this file (by default, the one in models/)."""
    path = path or MODEL_FILES["classic"]
    if not path.exists():
        raise SystemExit("Classic Model not found: run `uv run scripts/train_classic.py` first")
    model = joblib.load(path)
    return TrainedModel(
        name=MODEL_NAMES["classic"],
        tag_vocabulary=model["tag_vocabulary"],
        confidence_threshold=model["confidence_threshold"],
        score=classic_scorer(model["pipeline"]),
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
    # One dense coefficient row per Tag and calibration fold over every feature: stored as float32,
    # the model takes half the RAM, which matters on Render's 512 MB (on the merged data, the
    # Docker image after a prediction went from about 470 MB to 340 MB). Metrics are unchanged.
    # Done before tuning, so the Confidence Threshold is chosen on the scores the saved model gives.
    for fold in calibrated_folds(pipeline) or []:
        fold.estimator.coef_ = fold.estimator.coef_.astype(np.float32)
        fold.estimator.intercept_ = fold.estimator.intercept_.astype(np.float32)
    model = {"pipeline": pipeline, "tag_vocabulary": tag_vocabulary}

    validation_titles, validation_tags = load_split("validation")
    model["confidence_threshold"] = tune_confidence_threshold(
        classic_scorer(pipeline)(validation_titles), validation_tags, tag_vocabulary
    )
    print(
        f"Confidence Threshold (lowest reaching {PRECISION_TARGET:.0%} precision on validation): "
        f"{model['confidence_threshold']:.4f}"
    )

    svm = pipeline[-1].estimator.estimator
    model["training_report"] = {
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - started, 1),
        "train_posts": len(train_titles),
        "tags": len(tag_vocabulary),
        "hardware": "CPU",
        "settings": {
            "features": "TF-IDF words + char 2-4-grams",
            "classifier": "one-vs-rest linear SVM, sigmoid-calibrated (3 folds)",
            "C": svm.C,
            "class_weight": svm.class_weight,
        },
    }

    path = MODEL_FILES["classic"]
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    write_report("classic", load_classic_model())
    print(f"Saved {path} and its report")


if __name__ == "__main__":
    train()
