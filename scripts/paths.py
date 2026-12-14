"""Where the data and the trained models live, relative to the repository root.

Kept apart from the training scripts so that the web app can find the models without importing
torch or transformers. Every path is absolute: scripts work from any current directory.
"""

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
CLASSIC_MODEL_FILE = MODELS_DIR / "classic_model.joblib"
BERT_MODEL_DIR = MODELS_DIR / "bert_model"
BERT_SETTINGS_FILE = BERT_MODEL_DIR / "tag_suggestion.json"  # Confidence Threshold and Tag Vocabulary

# What each model is saved as, by model name: a file or a folder.
MODEL_PATHS = {"classic": CLASSIC_MODEL_FILE, "bert": BERT_MODEL_DIR}
# The file written last when each model is saved: its modification time tells a new model apart.
SAVED_MARKERS = {"classic": CLASSIC_MODEL_FILE, "bert": BERT_SETTINGS_FILE}
# Every file a saved model needs to load.
MODEL_FILES = {
    "classic": [CLASSIC_MODEL_FILE],
    "bert": [
        BERT_MODEL_DIR / name
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
    ] + [BERT_SETTINGS_FILE],
}


def model_presence(key: str) -> str:
    """'present' if every file of the saved model exists and is not empty, 'absent' if none does,
    'incomplete' otherwise (an interrupted copy, a deleted file...)."""
    found = [path.is_file() and path.stat().st_size > 0 for path in MODEL_FILES[key]]
    if all(found):
        return "present"
    return "incomplete" if any(path.exists() for path in MODEL_FILES[key]) else "absent"
