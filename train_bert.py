"""BERT Model: fine-tunes the BERT-family encoder chosen by the hardware scan as a multi-label
classifier (one sigmoid output per Tag in the Tag Vocabulary) on Titles truncated to 32 tokens.

Trains on the train split for a few epochs. After each epoch, the Confidence Threshold is tuned on
the validation split to reach the Precision Target and the epoch's validation Coverage is measured;
the epoch with the highest Coverage is kept. The model is saved with its Confidence Threshold and
Tag Vocabulary.

Usage: uv run train_bert.py
"""

import contextlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from evaluation import PRECISION_TARGET, evaluate, tune_confidence_threshold
from hardware_scan import HardwareProfile, apply_hardware_profile, detect_device, scan_hardware
from prepare_data import load_split, load_tag_vocabulary
from suggestion import TrainedModel

BERT_MODEL_DIR = Path("models") / "bert_model"
SUGGESTION_SETTINGS_FILE = "tag_suggestion.json"  # Confidence Threshold and Tag Vocabulary

MAX_TITLE_TOKENS = 32
EPOCHS = 4
LEARNING_RATE = 5e-5
WARMUP_FRACTION = 0.1
SEED = 42
SCORING_BATCH_SIZE = 128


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
    settings_file = BERT_MODEL_DIR / SUGGESTION_SETTINGS_FILE
    if not settings_file.exists():
        raise SystemExit(f"{settings_file} not found: run `uv run train_bert.py` first")
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    device = detect_device()
    tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_DIR).to(device)
    return TrainedModel(
        name="BERT Model",
        tag_vocabulary=settings["tag_vocabulary"],
        confidence_threshold=settings["confidence_threshold"],
        score=lambda titles: bert_scores(model, tokenizer, titles, device),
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
        f"{EPOCHS} epochs of {batches_per_epoch} batches..."
    )
    best = None  # (validation Coverage, epoch, Confidence Threshold)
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
        try:
            threshold = tune_confidence_threshold(scores, validation_tags, tag_vocabulary)
        except ValueError:
            print(f"{report}, no Confidence Threshold reaches {PRECISION_TARGET:.0%} precision on validation")
            continue
        coverage = evaluate(scores, validation_tags, tag_vocabulary, threshold).coverage
        print(
            f"{report}, validation Coverage {coverage:.1%} at Confidence Threshold {threshold:.4f} "
            f"({time.perf_counter() - started:.0f} s)"
        )
        if best is None or coverage > best[0]:
            best = (coverage, epoch, threshold)
            shutil.rmtree(staging_dir, ignore_errors=True)
            model.save_pretrained(staging_dir)
            tokenizer.save_pretrained(staging_dir)

    if best is None:
        raise SystemExit(f"No epoch reached {PRECISION_TARGET:.0%} precision on validation: nothing saved")
    coverage, epoch, threshold = best
    print(f"Best epoch: {epoch} (validation Coverage {coverage:.1%})")
    print(
        f"Confidence Threshold (lowest reaching {PRECISION_TARGET:.0%} precision on validation): {threshold:.4f}"
    )

    settings = {"confidence_threshold": threshold, "tag_vocabulary": tag_vocabulary, "best_epoch": epoch}
    (staging_dir / SUGGESTION_SETTINGS_FILE).write_text(json.dumps(settings, indent=1), encoding="utf-8")
    shutil.rmtree(BERT_MODEL_DIR, ignore_errors=True)
    staging_dir.rename(BERT_MODEL_DIR)
    print(f"Saved {BERT_MODEL_DIR}")


if __name__ == "__main__":
    train()
