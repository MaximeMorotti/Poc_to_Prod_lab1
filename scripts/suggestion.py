"""The Tag Suggestion contract shared by every model.

Given one score per Tag in the Tag Vocabulary and a model's Confidence Threshold,
a Tag Suggestion is at most 5 (Tag, score) pairs, all with score >= the threshold,
sorted by descending score. It may be empty.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

MAX_SUGGESTED_TAGS = 5

TagSuggestion = list[tuple[str, float]]


def tag_suggestion(
    scores: Sequence[float] | np.ndarray,
    tag_vocabulary: Sequence[str],
    confidence_threshold: float,
) -> TagSuggestion:
    """Turn one Title's per-Tag scores into its Tag Suggestion."""
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(tag_vocabulary),):
        raise ValueError(
            f"Expected {len(tag_vocabulary)} scores (one per Tag), got shape {scores.shape}"
        )
    ranked = np.argsort(-scores, kind="stable")[:MAX_SUGGESTED_TAGS]
    return [
        (tag_vocabulary[i], float(scores[i]))
        for i in ranked
        if scores[i] >= confidence_threshold
    ]


@dataclass(frozen=True)
class TrainedModel:
    """A saved model with everything prediction needs."""

    name: str
    tag_vocabulary: list[str]
    confidence_threshold: float
    score: Callable[[list[str]], np.ndarray]  # one score per Tag, for each Title
    # What training recorded (date, duration, settings, per-epoch history), saved with the model.
    # None for a model saved before training reports existed.
    training_report: dict[str, Any] | None = None

    def suggest(self, title: str) -> TagSuggestion:
        return tag_suggestion(self.score([title])[0], self.tag_vocabulary, self.confidence_threshold)
