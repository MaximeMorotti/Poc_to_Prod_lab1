"""Data preparation: raw CSV -> Posts, Tag Vocabulary and a persisted 80/10/10 split.

The raw CSV has one row per (Post, Tag) pair. This script regroups the rows into Posts
(Title + set of Tags), keeps the Tag Vocabulary (Tags carried by at least 10 Posts),
drops Posts left with no Tag, and saves one random split by Post with a fixed seed.
Both the Classic Model and the BERT Model read this same split.

Usage: uv run prepare_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_CSV = Path("stackoverflow_posts.csv")
DATA_DIR = Path("data")
POSTS_FILE = DATA_DIR / "posts.csv"
TAG_VOCABULARY_FILE = DATA_DIR / "tag_vocabulary.json"

MIN_POSTS_PER_TAG = 10
SPLIT_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}
SEED = 42
TAG_SEPARATOR = " "  # Stack Overflow Tags never contain spaces


def prepare(raw_csv: Path = RAW_CSV) -> None:
    rows = pd.read_csv(raw_csv)
    posts = (
        rows.groupby("post_id")
        .agg(title=("title", "first"), tags=("tag_name", lambda t: set(t)))
        .reset_index()
    )
    print(f"Posts in raw data: {len(posts)}")

    posts_per_tag = posts["tags"].explode().value_counts()
    tag_vocabulary = sorted(posts_per_tag[posts_per_tag >= MIN_POSTS_PER_TAG].index)
    print(f"Tag Vocabulary size (Tags on >= {MIN_POSTS_PER_TAG} Posts): {len(tag_vocabulary)}")

    vocabulary = set(tag_vocabulary)
    posts["tags"] = posts["tags"].map(lambda tags: tags & vocabulary)
    has_tag = posts["tags"].map(bool)
    print(f"Posts dropped (no Tag in the Tag Vocabulary): {(~has_tag).sum()}")
    posts = posts[has_tag].sort_values("post_id").reset_index(drop=True)
    print(f"Posts kept: {len(posts)}")

    order = np.random.default_rng(SEED).permutation(len(posts))
    n_train = round(SPLIT_FRACTIONS["train"] * len(posts))
    n_validation = round(SPLIT_FRACTIONS["validation"] * len(posts))
    split = np.empty(len(posts), dtype=object)
    split[order[:n_train]] = "train"
    split[order[n_train : n_train + n_validation]] = "validation"
    split[order[n_train + n_validation :]] = "test"
    posts["split"] = split
    print("Split: " + ", ".join(f"{name} {(split == name).sum()}" for name in SPLIT_FRACTIONS))

    DATA_DIR.mkdir(exist_ok=True)
    posts["tags"] = posts["tags"].map(lambda tags: TAG_SEPARATOR.join(sorted(tags)))
    posts[["post_id", "title", "tags", "split"]].to_csv(POSTS_FILE, index=False)
    TAG_VOCABULARY_FILE.write_text(json.dumps(tag_vocabulary, indent=1), encoding="utf-8")
    print(f"Saved {POSTS_FILE} and {TAG_VOCABULARY_FILE}")


def load_split(name: str) -> tuple[list[str], list[set[str]]]:
    """Return the Titles and Tag sets of one split: 'train', 'validation' or 'test'."""
    if not POSTS_FILE.exists():
        raise SystemExit(f"{POSTS_FILE} not found: run `uv run prepare_data.py` first")
    posts = pd.read_csv(POSTS_FILE, keep_default_na=False)
    posts = posts[posts["split"] == name]
    return posts["title"].tolist(), [set(t.split(TAG_SEPARATOR)) for t in posts["tags"]]


def load_tag_vocabulary() -> list[str]:
    return json.loads(TAG_VOCABULARY_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    prepare()
