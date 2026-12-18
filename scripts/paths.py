"""Where the data and the trained models live, relative to the repository root.

Every path is absolute: scripts work from any current directory.
"""

import hashlib
from pathlib import Path

ROOT = Path(__file__).parent.parent  # scripts/ lives one level below the repository root
SCRIPTS_DIR = ROOT / "scripts"

DATA_DIR = ROOT / "data"
OLD_CSV = DATA_DIR / "stackoverflow_posts.csv"  # one row per (Post, Tag), Posts from about 2009
NEW_CSV = DATA_DIR / "stackoverflow_questions.csv"  # one row per Post, recent Titles
# The raw data every model trains on. This is the only place to choose it. "merged" won the
# dataset comparison (issue #7) but missed the Precision Target on test with every Classic Model
# setting tried (80-82%), so the fallback "new" is used (issue #9).
DATASETS = {"old": [OLD_CSV], "new": [NEW_CSV], "merged": [OLD_CSV, NEW_CSV]}
DATASET = "new"
RAW_CSVS = DATASETS[DATASET]
POSTS_FILE = DATA_DIR / "posts.csv"
TAG_VOCABULARY_FILE = DATA_DIR / "tag_vocabulary.json"

MODELS_DIR = ROOT / "models"
MODEL_NAMES = {"classic": "Classic Model", "bert": "BERT Model"}
# The single file each model is saved as, by model name.
MODEL_FILES = {"classic": MODELS_DIR / "classic_model.joblib", "bert": MODELS_DIR / "bert_model.npz"}
# The Model Versions downloaded from GitHub, one folder each, when the app uses a registry.
VERSIONS_DIR = MODELS_DIR / "versions"


def model_presence(path: Path) -> str:
    """'present', 'incomplete' (an empty file: an interrupted copy) or 'absent'."""
    if not path.is_file():
        return "absent"
    return "present" if path.stat().st_size > 0 else "incomplete"


def fingerprint(path: Path) -> str:
    """The file's SHA-256."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()
