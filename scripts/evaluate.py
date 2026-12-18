"""Evaluate a trained model on the test split.

Reports the model's Confidence Threshold (tuned on validation at training time),
then precision, Coverage and recall on test, and a few example Tag Suggestions.

Usage: uv run scripts/evaluate.py [--model classic|bert]
"""

import argparse

from evaluation import PRECISION_TARGETS, evaluate
from predict import MODELS, add_model_argument, format_suggestion
from prepare_data import load_split
from suggestion import tag_suggestion

N_EXAMPLES = 8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_model_argument(parser)
    args = parser.parse_args()

    model = MODELS[args.model]()
    titles, true_tags = load_split("test")
    scores = model.score(titles)
    metrics = evaluate(scores, true_tags, model.tag_vocabulary, model.confidence_threshold)

    print(f"{model.name} on the test split ({metrics.n_posts} Posts)")
    print(f"  Confidence Threshold: {model.confidence_threshold:.4f}")
    print(f"  Precision:            {metrics.precision:.1%}  (target {PRECISION_TARGETS[args.model]:.0%})")
    print(f"  Coverage:             {metrics.coverage:.1%}")
    print(f"  Recall:               {metrics.recall:.1%}")
    print(f"  Suggested Tags:       {metrics.n_suggested_tags}")

    print("\nExample Tag Suggestions:")
    for title, tags, post_scores in list(zip(titles, true_tags, scores))[:N_EXAMPLES]:
        suggestion = tag_suggestion(post_scores, model.tag_vocabulary, model.confidence_threshold)
        print(f"- {title}")
        print(f"    true:      {', '.join(sorted(tags))}")
        print(f"    suggested: {format_suggestion(suggestion)}")


if __name__ == "__main__":
    main()
