"""Confidence Threshold tuning and metrics, shared by every model.

All functions take a model's scores (one row per Post, one column per Tag in the
Tag Vocabulary) and the Posts' true Tags; they never look inside a model.

- precision: share of suggested Tags that are correct (micro, over all Posts)
- Coverage: share of Posts whose Tag Suggestion is not empty
- recall: share of the Posts' true Tags (within the Tag Vocabulary) that are suggested
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from suggestion import MAX_SUGGESTED_TAGS, tag_suggestion

PRECISION_TARGET = 0.85  # the Classic Model's
# The precision each model must keep on test. The BERT Model's is lower: it trades precision for
# Coverage, and the web app shows both figures when the Author chooses a model.
PRECISION_TARGETS = {"classic": PRECISION_TARGET, "bert": 0.75}
# The precision each Confidence Threshold is tuned for on validation. The BERT Model loses a few
# points from validation to test (issue #10), hence its margin.
TUNING_PRECISION = {"classic": PRECISION_TARGET, "bert": 0.80}
COVERAGE_TARGET = 0.50  # the POC succeeds if a model reaches both targets on test


@dataclass(frozen=True)
class Metrics:
    precision: float
    coverage: float
    recall: float
    n_posts: int
    n_suggested_tags: int


def tune_confidence_threshold(
    scores: np.ndarray,
    true_tags: Sequence[set[str]],
    tag_vocabulary: Sequence[str],
    precision_target: float = PRECISION_TARGET,
) -> float:
    """Return the lowest Confidence Threshold whose precision reaches the target.

    Only the top-5 scores of each Post can ever be suggested, so they are the only
    candidate thresholds. Raises ValueError when no threshold reaches the target.
    """
    top_scores, top_correct = _top_scores_and_correct(scores, true_tags, tag_vocabulary)
    for threshold in np.unique(top_scores):
        shown = top_scores >= threshold
        if (shown & top_correct).sum() / shown.sum() >= precision_target:
            return float(threshold)
    raise ValueError(f"No Confidence Threshold reaches a precision of {precision_target:.0%}")


def threshold_curve(
    scores: np.ndarray,
    true_tags: Sequence[set[str]],
    tag_vocabulary: Sequence[str],
    max_points: int = 200,
) -> list[dict[str, float]]:
    """Precision and Coverage at Confidence Thresholds spread over the candidate thresholds.

    Candidates are the top-5 scores, as in tune_confidence_threshold; at most max_points of them,
    evenly spaced in rank. Thresholds where no Tag is suggested are left out.
    """
    top_scores, top_correct = _top_scores_and_correct(scores, true_tags, tag_vocabulary)
    candidates = np.unique(top_scores)
    if len(candidates) > max_points:
        candidates = candidates[np.linspace(0, len(candidates) - 1, max_points).round().astype(int)]
    curve = []
    for threshold in candidates:
        shown = top_scores >= threshold
        if shown.any():
            curve.append({
                "threshold": float(threshold),
                "precision": float((shown & top_correct).sum() / shown.sum()),
                "coverage": float(shown.any(axis=1).mean()),
            })
    return curve


def _top_scores_and_correct(
    scores: np.ndarray, true_tags: Sequence[set[str]], tag_vocabulary: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Each Post's top-5 scores, and whether each of those Tags is one of the Post's true Tags."""
    scores = np.asarray(scores, dtype=float)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :MAX_SUGGESTED_TAGS]
    top_scores = np.take_along_axis(scores, top, axis=1)
    top_correct = np.array(
        [[tag_vocabulary[j] in tags for j in row] for row, tags in zip(top, true_tags)],
        dtype=bool,
    ).reshape(top.shape)
    return top_scores, top_correct


def evaluate(
    scores: np.ndarray,
    true_tags: Sequence[set[str]],
    tag_vocabulary: Sequence[str],
    confidence_threshold: float,
) -> Metrics:
    """Measure precision, Coverage and recall of the Tag Suggestions at a threshold."""
    vocabulary = set(tag_vocabulary)
    n_suggested = n_correct = n_covered = n_true = 0
    for post_scores, tags in zip(scores, true_tags):
        suggested = {tag for tag, _ in tag_suggestion(post_scores, tag_vocabulary, confidence_threshold)}
        n_suggested += len(suggested)
        n_correct += len(suggested & tags)
        n_covered += bool(suggested)
        n_true += len(tags & vocabulary)
    return Metrics(
        precision=n_correct / n_suggested if n_suggested else float("nan"),
        coverage=n_covered / len(true_tags) if len(true_tags) else float("nan"),
        recall=n_correct / n_true if n_true else float("nan"),
        n_posts=len(true_tags),
        n_suggested_tags=n_suggested,
    )
