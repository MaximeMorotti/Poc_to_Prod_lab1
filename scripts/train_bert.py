"""BERT Model: fine-tunes the BERT-family encoder chosen by the hardware scan as a multi-label
classifier (one sigmoid output per Tag in the Tag Vocabulary) on Titles truncated to 32 tokens.

Trains on the train split for up to 30 epochs, with early stopping. After each epoch, the
Confidence Threshold is tuned on the validation split to reach the Precision Target and the epoch's
validation Coverage is measured; the epoch with the highest Coverage is kept. Training stops early
once Coverage has not improved for PATIENCE epochs in a row. The model is saved with its Confidence
Threshold and Tag Vocabulary.

Usage: uv run scripts/train_bert.py
"""

import contextlib
import json
import math
import shutil
import time
from datetime import datetime

import numpy as np
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluation import PRECISION_TARGET, evaluate, tune_confidence_threshold
from hardware_scan import HardwareProfile, apply_hardware_profile, detect_device, scan_hardware
from paths import BERT_MODEL_DIR, BERT_SETTINGS_FILE, ROOT
from prepare_data import load_split, load_tag_vocabulary
from suggestion import TrainedModel

MAX_TITLE_TOKENS = 32
EPOCHS = 30  # upper bound; the learning rate decays linearly over all of them
# 441 validation Posts make Coverage noisy (about ±2 points): a patience of 1 would stop on noise.
PATIENCE = 3
LEARNING_RATE = 5e-5
WARMUP_FRACTION = 0.1
SEED = 42
SCORING_BATCH_SIZE = 128


class EarlyStopping:
    """Counts the epochs in a row whose validation Coverage does not beat the best so far.

    An epoch where no Confidence Threshold reaches the Precision Target (Coverage None) counts as
    no improvement.
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best_coverage: float | None = None
        self.epochs_without_improvement = 0

    def update(self, coverage: float | None) -> bool:
        """Records one epoch's validation Coverage; True if it is a new best."""
        if coverage is not None and (self.best_coverage is None or coverage > self.best_coverage):
            self.best_coverage = coverage
            self.epochs_without_improvement = 0
            return True
        self.epochs_without_improvement += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.epochs_without_improvement >= self.patience


def tokenize(tokenizer, titles: list[str]) -> dict[str, torch.Tensor]:
    return tokenizer(titles, truncation=True, max_length=MAX_TITLE_TOKENS, padding=True, return_tensors="pt")


def autocast(device: str, mixed_precision: str | None):
    if mixed_precision is None:
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
    return torch.autocast(device_type=device, dtype=dtype)


def bert_scores(model, tokenizer, titles: list[str], device: str) -> np.ndarray:
    """One sigmoid score per Tag in the model's Tag Vocabulary, for each Title.

    Always in full precision, also during training: the Confidence Threshold tuned on these
    scores must hold for the scores `predict` and `evaluate` compute.
    """
    model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(titles), SCORING_BATCH_SIZE):
            inputs = tokenize(tokenizer, titles[start : start + SCORING_BATCH_SIZE]).to(device)
            batches.append(torch.sigmoid(model(**inputs).logits).cpu().numpy())
    return np.concatenate(batches) if batches else np.empty((0, model.config.num_labels))


def load_bert_model() -> TrainedModel:
    if not BERT_SETTINGS_FILE.exists():
        raise SystemExit(f"{BERT_SETTINGS_FILE.relative_to(ROOT)} not found: run `uv run scripts/train_bert.py` first")
    settings = json.loads(BERT_SETTINGS_FILE.read_text(encoding="utf-8"))
    device = detect_device()
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR).to(device)
    return TrainedModel(
        name="BERT Model",
        tag_vocabulary=settings["tag_vocabulary"],
        confidence_threshold=settings["confidence_threshold"],
        score=lambda titles: bert_scores(model, tokenizer, titles, device),
        # Models saved before training reports existed only recorded their best epoch.
        training_report=settings.get("training_report")
        or ({"best_epoch": settings["best_epoch"]} if "best_epoch" in settings else None),
    )


def build_model(profile: HardwareProfile, tag_vocabulary: list[str], tag_matrix: torch.Tensor):
    tokenizer = AutoTokenizer.from_pretrained(profile.bert_variant)
    model = AutoModelForSequenceClassification.from_pretrained(
        profile.bert_variant,
        num_labels=len(tag_vocabulary),
        problem_type="multi_label_classification",  # sigmoid outputs, binary cross-entropy loss
        id2label=dict(enumerate(tag_vocabulary)),
        label2id={tag: i for i, tag in enumerate(tag_vocabulary)},
    )
    # Start each Tag's output at its base rate in the train split instead of 0.5. From 0.5, the
    # first updates push every Tag's output down at once, the encoder's features die, and training
    # stays stuck at predicting base rates: no Tag ever clears the Precision Target.
    tag_rate = tag_matrix.mean(dim=0).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():
        model.classifier.bias.copy_(torch.log(tag_rate / (1 - tag_rate)))
    return tokenizer, model.to(profile.device)


def build_optimizer(model, steps: int):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(WARMUP_FRACTION * steps), steps)
    return optimizer, scheduler


def train() -> None:
    profile = scan_hardware()
    apply_hardware_profile(profile)
    print(profile.describe())
    torch.manual_seed(SEED)

    tag_vocabulary = load_tag_vocabulary()
    train_titles, train_tags = load_split("train")
    validation_titles, validation_tags = load_split("validation")
    tag_matrix = torch.tensor(
        MultiLabelBinarizer(classes=tag_vocabulary).fit_transform(train_tags), dtype=torch.float32
    )

    tokenizer, model = build_model(profile, tag_vocabulary, tag_matrix)
    batches_per_epoch = math.ceil(len(train_titles) / profile.batch_size)
    optimizer, scheduler = build_optimizer(model, EPOCHS * batches_per_epoch)
    # fp16 gradients can underflow; bf16 has float32's range and needs no scaling.
    scaler = torch.amp.GradScaler(profile.device, enabled=profile.mixed_precision == "fp16")
    generator = torch.Generator().manual_seed(SEED)

    print(
        f"\nTraining the BERT Model on {len(train_titles)} Posts, {len(tag_vocabulary)} Tags, "
        f"up to {EPOCHS} epochs of {batches_per_epoch} batches (early stopping patience {PATIENCE})..."
    )
    training_started = time.perf_counter()
    history = []  # one entry per epoch, saved with the model
    best = None  # (validation Coverage, epoch, Confidence Threshold)
    early_stopping = EarlyStopping(PATIENCE)
    staging_dir = BERT_MODEL_DIR.with_name(BERT_MODEL_DIR.name + ".best")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        started, total_loss = time.perf_counter(), 0.0
        order = torch.randperm(len(train_titles), generator=generator)
        progress_every = max(1, batches_per_epoch // 50)
        for step, batch in enumerate(order.split(profile.batch_size), 1):
            inputs = tokenize(tokenizer, [train_titles[i] for i in batch]).to(profile.device)
            with autocast(profile.device, profile.mixed_precision):
                loss = model(**inputs, labels=tag_matrix[batch].to(profile.device)).loss
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            if step % progress_every == 0 or step == batches_per_epoch:
                # Read by the web app (app.py) to draw the progress bar.
                print(f"Progress: epoch {epoch}/{EPOCHS}, batch {step}/{batches_per_epoch}", flush=True)

        scores = bert_scores(model, tokenizer, validation_titles, profile.device)
        report = f"Epoch {epoch}: train loss {total_loss / batches_per_epoch:.4f}"
        epoch_record = {"epoch": epoch, "train_loss": total_loss / batches_per_epoch}
        try:
            threshold = tune_confidence_threshold(scores, validation_tags, tag_vocabulary)
        except ValueError:
            coverage = None
            print(f"{report}, no Confidence Threshold reaches {PRECISION_TARGET:.0%} precision on validation")
        else:
            metrics = evaluate(scores, validation_tags, tag_vocabulary, threshold)
            coverage = metrics.coverage
            epoch_record.update(
                threshold=threshold, precision=metrics.precision, coverage=coverage, recall=metrics.recall
            )
            print(
                f"{report}, validation Coverage {coverage:.1%} at Confidence Threshold {threshold:.4f} "
                f"({time.perf_counter() - started:.0f} s)"
            )
        history.append({**epoch_record, "seconds": round(time.perf_counter() - started, 1)})
        if early_stopping.update(coverage):
            best = (coverage, epoch, threshold)
            shutil.rmtree(staging_dir, ignore_errors=True)
            model.save_pretrained(staging_dir)
            tokenizer.save_pretrained(staging_dir)
        if early_stopping.should_stop and epoch < EPOCHS:
            print(f"Early stopping after epoch {epoch} (no improvement for {PATIENCE} epochs)")
            break

    if best is None:
        raise SystemExit(f"No epoch reached {PRECISION_TARGET:.0%} precision on validation: nothing saved")
    coverage, epoch, threshold = best
    print(f"Best epoch: {epoch} (validation Coverage {coverage:.1%})")
    print(
        f"Confidence Threshold (lowest reaching {PRECISION_TARGET:.0%} precision on validation): {threshold:.4f}"
    )

    training_report = {
        "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - training_started, 1),
        "train_posts": len(train_titles),
        "tags": len(tag_vocabulary),
        "hardware": f"{profile.device} ({profile.device_name})",
        "settings": {
            "bert_variant": profile.bert_variant,
            "batch_size": profile.batch_size,
            "mixed_precision": profile.mixed_precision or "off",
            "max_epochs": EPOCHS,
            "patience": PATIENCE,
            "learning_rate": LEARNING_RATE,
            "max_title_tokens": MAX_TITLE_TOKENS,
        },
        "best_epoch": epoch,
        "history": history,
    }
    settings = {
        "confidence_threshold": threshold,
        "tag_vocabulary": tag_vocabulary,
        "best_epoch": epoch,
        "training_report": training_report,
    }
    (staging_dir / BERT_SETTINGS_FILE.name).write_text(json.dumps(settings, indent=1), encoding="utf-8")
    shutil.rmtree(BERT_MODEL_DIR, ignore_errors=True)
    staging_dir.rename(BERT_MODEL_DIR)
    print(f"Saved {BERT_MODEL_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    train()
