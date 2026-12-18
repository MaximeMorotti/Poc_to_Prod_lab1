"""Compare every trained model on the test split and state the POC verdict.

Each model is measured at its own Confidence Threshold (tuned on validation at training time):
raw scores are never compared directly, only Coverage at equal precision. The POC succeeds when
at least one model reaches its Precision Target (85% for the Classic Model, 75% for the BERT
Model) and the Coverage Target (50%) on test.

Prints Markdown: the comparison table, example Tag Suggestions from every model (including empty
ones) and the verdict, ready to paste into the README's results section.

Usage: uv run scripts/compare.py [classic] [bert]   (default: every model)
"""

import argparse
import sys
from dataclasses import dataclass

import numpy as np

from evaluation import COVERAGE_TARGET, PRECISION_TARGETS, Metrics, evaluate
from predict import MODELS, format_suggestion
from prepare_data import load_split
from suggestion import TagSuggestion, TrainedModel, tag_suggestion

N_FIRST_EXAMPLES = 6


@dataclass(frozen=True)
class ModelResult:
    model: TrainedModel
    precision_target: float
    metrics: Metrics
    suggestions: list[TagSuggestion]  # one per test Post

    @property
    def meets_targets(self) -> bool:
        return self.metrics.precision >= self.precision_target and self.metrics.coverage >= COVERAGE_TARGET


def measure(model: TrainedModel, precision_target: float, titles: list[str], true_tags: list[set[str]]) -> ModelResult:
    scores = model.score(titles)
    return ModelResult(
        model=model,
        precision_target=precision_target,
        metrics=evaluate(scores, true_tags, model.tag_vocabulary, model.confidence_threshold),
        suggestions=[tag_suggestion(s, model.tag_vocabulary, model.confidence_threshold) for s in scores],
    )


def pick_examples(results: list[ModelResult]) -> list[int]:
    """The first few test Posts, plus the first Post for each pattern of empty Tag Suggestions
    across the models (which models suggest nothing) that the first few do not show."""
    empty = np.array([[not s for s in r.suggestions] for r in results]).T  # Posts x models
    picked = list(range(min(N_FIRST_EXAMPLES, len(empty))))
    for pattern in {tuple(row) for row in empty if any(row)}:
        if not any(tuple(empty[i]) == pattern for i in picked):
            picked.append(next(i for i, row in enumerate(empty) if tuple(row) == pattern))
    return sorted(picked)


def comparison_table(results: list[ModelResult]) -> str:
    lines = [
        "| Model | Confidence Threshold | Precision | Coverage | Recall | Suggested Tags |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        m = r.metrics
        lines.append(
            f"| {r.model.name} | {r.model.confidence_threshold:.4f} | {m.precision:.1%} | "
            f"{m.coverage:.1%} | {m.recall:.1%} | {m.n_suggested_tags} |"
        )
    return "\n".join(lines)


def examples_table(results: list[ModelResult], titles: list[str], true_tags: list[set[str]]) -> str:
    lines = [
        "| Title | True Tags | " + " | ".join(r.model.name for r in results) + " |",
        "| --- | --- | " + " | ".join("---" for _ in results) + " |",
    ]
    for i in pick_examples(results):
        cells = [titles[i].replace("|", "\\|"), ", ".join(sorted(true_tags[i]))]
        cells += [format_suggestion(r.suggestions[i]) for r in results]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def target_report(result: ModelResult) -> str:
    m, name = result.metrics, result.model.name
    precision_ok = m.precision >= result.precision_target
    coverage_ok = m.coverage >= COVERAGE_TARGET
    precision = f"{'reaches' if precision_ok else 'misses'} its Precision Target ({m.precision:.1%}, target {result.precision_target:.0%})"
    coverage = f"{'reaches' if coverage_ok else 'misses'} the Coverage Target ({m.coverage:.1%})"
    joiner = "and" if precision_ok == coverage_ok else "but"
    return f"the {name} {precision} {joiner} {coverage}"


def verdict(results: list[ModelResult]) -> str:
    targets = f"its Precision Target and Coverage ≥ {COVERAGE_TARGET:.0%} on test"
    passing = [r for r in results if r.meets_targets]
    if not passing:
        details = "; ".join(target_report(r) for r in results)
        return f"**The POC fails**: no model reaches {targets}. In detail, {details}."
    best = max(passing, key=lambda r: r.metrics.coverage)
    names = " and the ".join(r.model.name for r in passing)
    return (
        f"**The POC succeeds**: the {names} {'reach' if len(passing) > 1 else 'reaches'} {targets}. "
        f"The {best.model.name} is preferred: it has the highest Coverage "
        f"({best.metrics.coverage:.1%}) among the models meeting both targets."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="*", choices=list(MODELS), help="the models to compare (default: all)")
    keys = list(dict.fromkeys(parser.parse_args().models)) or list(MODELS)

    sys.stdout.reconfigure(encoding="utf-8")  # "≥" does not exist in the Windows console's code page
    titles, true_tags = load_split("test")
    results = [measure(MODELS[key](), PRECISION_TARGETS[key], titles, true_tags) for key in keys]

    print(f"### Comparison on the test split ({len(titles)} Posts)\n")
    print(comparison_table(results))
    print("\n### Example Tag Suggestions\n")
    print(examples_table(results, titles, true_tags))
    print("\n### Verdict\n")
    print(verdict(results))


if __name__ == "__main__":
    main()
