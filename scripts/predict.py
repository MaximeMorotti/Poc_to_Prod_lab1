"""Suggest Tags for a Title from the command line.

Usage: uv run scripts/predict.py "How do I parse JSON in C#?" [--model classic|bert]
"""

import argparse
from collections.abc import Callable
from pathlib import Path

from light_bert import load_light_bert
from paths import MODEL_FILES
from suggestion import TagSuggestion, TrainedModel
from train_classic import load_classic_model


def load_bert_model(path: Path | None = None) -> TrainedModel:
    """The model saved in this file (by default, the one in models/)."""
    path = path or MODEL_FILES["bert"]
    if not path.exists():
        raise SystemExit("BERT Model not found: run `uv run --group train scripts/train_bert.py` first")
    return load_light_bert(path)


# Every trained model, by command-line name. Each loader takes the file to read (by default, the
# one in models/) and returns a TrainedModel.
MODELS: dict[str, Callable[..., TrainedModel]] = {
    "classic": load_classic_model,
    "bert": load_bert_model,
}


def add_model_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", choices=list(MODELS), default="classic")


def format_suggestion(suggestion: TagSuggestion) -> str:
    if not suggestion:
        return "(no Tag above the Confidence Threshold)"
    return ", ".join(f"{tag} ({score:.2f})" for tag, score in suggestion)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("title", help="the Title of the Post")
    add_model_argument(parser)
    args = parser.parse_args()

    model = MODELS[args.model]()
    print(f"{model.name} - Confidence Threshold {model.confidence_threshold:.4f}")
    print(f"Tag Suggestion: {format_suggestion(model.suggest(args.title))}")


if __name__ == "__main__":
    main()
