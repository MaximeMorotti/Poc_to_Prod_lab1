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

PRECISION_TARGET = 0.85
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
    scores = np.asarray(scores, dtype=float)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :MAX_SUGGESTED_TAGS]
    top_scores = np.take_along_axis(scores, top, axis=1)
    top_correct = np.array(
        [[tag_vocabulary[j] in tags for j in row] for row, tags in zip(top, true_tags)],
        dtype=bool,
    ).reshape(top.shape)

    for threshold in np.unique(top_scores):
        shown = top_scores >= threshold
        if (shown & top_correct).sum() / shown.sum() >= precision_target:
            return float(threshold)
    raise ValueError(f"No Confidence Threshold reaches a precision of {precision_target:.0%}")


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
