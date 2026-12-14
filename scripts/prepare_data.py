"""Data preparation: raw CSVs -> Posts, Tag Vocabulary and a persisted 80/10/10 split.

Reads the raw files of the dataset chosen in paths.py (old, new or merged) and regroups them into
Posts (Title + set of Tags). Two raw formats exist:
- the old one, one row per (Post, Tag) pair, with a post id;
- the new one, one row per Post: `;` separator, UTF-8 with BOM, Title in `question`, Tags in
  `tag1` to `tag5` (empty cells ignored), no post id.

Cleaning (the rules adopted by the dataset comparison, and only those): duplicated Titles (case and
spaces ignored) keep their first Post, Posts with an empty Title or no Tag are dropped, and the
generic Tags are excluded before the Tag Vocabulary threshold. The Tag Vocabulary keeps Tags
carried by at least 10 Posts, Posts left with no Tag are dropped, and one random split by Post is
saved with a fixed seed. Both the Classic Model and the BERT Model read this same split.

Usage: uv run scripts/prepare_data.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from paths import DATA_DIR, POSTS_FILE, RAW_CSVS, ROOT, TAG_VOCABULARY_FILE

MIN_POSTS_PER_TAG = 10
SPLIT_FRACTIONS = {"train": 0.8, "validation": 0.1, "test": 0.1}
SEED = 42
TAG_SEPARATOR = " "  # Stack Overflow Tags never contain spaces
# Tags that describe the kind of Post rather than its technology: a Title cannot predict them.
GENERIC_TAGS = {"best-practices", "advice", "tooling-recommendation"}
NEW_FORMAT_TAG_COLUMNS = [f"tag{i}" for i in range(1, 6)]


def _tag_set(cells) -> set[str]:
    """Raw Tag cells -> set of Tags, spaces stripped and empty cells ignored."""
    return {tag.strip() for tag in cells if tag.strip()}


def read_posts(raw_csv: Path) -> pd.DataFrame:
    """One raw file -> Posts with columns post_id (str), title (str) and tags (set of str).

    Everything is read as text with no missing-value guessing, so that the Tag `null` or a
    Title `NA` stay what they are.
    """
    header = raw_csv.open(encoding="utf-8-sig").readline()
    if header.startswith("post_id,"):  # old format: one row per (Post, Tag)
        rows = pd.read_csv(raw_csv, dtype=str, keep_default_na=False)
        rows["numeric_post_id"] = rows["post_id"].astype(int)  # groups sorted by post id, as numbers
        posts = (
            rows.groupby("numeric_post_id")
            .agg(post_id=("post_id", "first"), title=("title", "first"), tags=("tag_name", _tag_set))
            .reset_index(drop=True)
        )
        return posts
    if header.startswith("question;"):  # new format: one row per Post, Tags in columns
        rows = pd.read_csv(raw_csv, sep=";", encoding="utf-8-sig", dtype=str, keep_default_na=False)
        return pd.DataFrame({
            # No post id in this format: the data row number (from 1) is stable as long as the
            # file is, and the prefix keeps it apart from the old dataset's numeric post ids.
            "post_id": [f"{raw_csv.stem}-{row}" for row in range(1, len(rows) + 1)],
            "title": rows["question"],
            "tags": rows[NEW_FORMAT_TAG_COLUMNS].apply(_tag_set, axis=1),
        })
    raise SystemExit(f"{raw_csv.relative_to(ROOT)}: unknown raw format (header {header.strip()!r})")


def clean(posts: pd.DataFrame) -> pd.DataFrame:
    """Drop empty Titles, duplicated Titles (keeping the first Post), generic Tags and Posts with no Tag."""
    empty = posts["title"].str.strip() == ""
    print(f"Posts dropped (empty Title): {empty.sum()}")
    posts = posts[~empty]
    normalised = posts["title"].map(lambda title: " ".join(title.lower().split()))
    duplicated = normalised.duplicated()
    print(f"Posts dropped (duplicated Title): {duplicated.sum()}")
    posts = posts[~duplicated].copy()
    posts["tags"] = posts["tags"].map(lambda tags: tags - GENERIC_TAGS)
    has_tag = posts["tags"].map(bool)
    print(f"Posts dropped (no Tag besides generic ones): {(~has_tag).sum()}")
    return posts[has_tag]


def prepare(raw_csvs: list[Path] = RAW_CSVS) -> None:
    posts = pd.concat([read_posts(raw_csv) for raw_csv in raw_csvs], ignore_index=True)
    print(f"Posts in raw data ({', '.join(p.name for p in raw_csvs)}): {len(posts)}")
    posts = clean(posts)

    posts_per_tag = posts["tags"].explode().value_counts()
    tag_vocabulary = sorted(posts_per_tag[posts_per_tag >= MIN_POSTS_PER_TAG].index)
    print(f"Tag Vocabulary size (Tags on >= {MIN_POSTS_PER_TAG} Posts): {len(tag_vocabulary)}")

    vocabulary = set(tag_vocabulary)
    posts["tags"] = posts["tags"].map(lambda tags: tags & vocabulary)
    has_tag = posts["tags"].map(bool)
    print(f"Posts dropped (no Tag in the Tag Vocabulary): {(~has_tag).sum()}")
    # Raw files in order, each in its own order: post id for the old format, row for the new.
    posts = posts[has_tag].reset_index(drop=True)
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
    print(f"Saved {POSTS_FILE.relative_to(ROOT)} and {TAG_VOCABULARY_FILE.relative_to(ROOT)}")


def load_split(name: str) -> tuple[list[str], list[set[str]]]:
    """Return the Titles and Tag sets of one split: 'train', 'validation' or 'test'."""
    if not POSTS_FILE.exists():
        raise SystemExit(f"{POSTS_FILE.relative_to(ROOT)} not found: run `uv run scripts/prepare_data.py` first")
    posts = pd.read_csv(POSTS_FILE, dtype=str, keep_default_na=False)
    posts = posts[posts["split"] == name]
    return posts["title"].tolist(), [set(t.split(TAG_SEPARATOR)) for t in posts["tags"]]


def load_tag_vocabulary() -> list[str]:
    return json.loads(TAG_VOCABULARY_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    prepare()
