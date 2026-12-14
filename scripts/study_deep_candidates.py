"""Study of lightweight deep learning candidates to replace the BERT Model (issue #10).

Two candidates, both built on a small sentence encoder (all-MiniLM-L6-v2, 22M parameters), both
served in production by ONNX Runtime instead of torch (fp32 or int8 weights, chosen on validation):

- embeddings: the encoder is frozen; its mean-pooled Title embedding feeds a one-vs-rest
  logistic regression trained on the train split (C chosen on validation Coverage).
- finetuned: the encoder is fine-tuned end to end with one sigmoid output per Tag, with the
  BERT Model's recipe (base-rate bias, early stopping on validation Coverage).

Each candidate is scored like the Classic Model: Confidence Threshold tuned on validation (on the
scores of the exported ONNX model, the one production would serve), then precision, Coverage
and recall on test, measured once.

The exported models are written to models/study/<candidate>/; scripts/study_deep_cost.py measures
what they cost in production.

Usage: uv run --with onnxruntime==1.32.0 --with onnx==1.23.2 scripts/study_deep_candidates.py [embeddings] [finetuned]
"""

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from evaluation import PRECISION_TARGET, evaluate, tune_confidence_threshold
from prepare_data import load_split, load_tag_vocabulary
from study_deep_cost import MAX_TITLE_TOKENS, STUDY_DIR, onnx_scorer
from train_bert import EarlyStopping

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42

# embeddings candidate
C_GRID = [1, 3, 10, 30, 100, 300]

# finetuned candidate
EPOCHS = 40
PATIENCE = 4
BATCH_SIZE = 32
ENCODER_LEARNING_RATE = 1e-4
HEAD_LEARNING_RATE = 3e-3
WARMUP_FRACTION = 0.1


def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


class Tagger(torch.nn.Module):
    """Encoder + mean pooling + one linear output per Tag, sigmoid scores (what ONNX exports)."""

    def __init__(self, encoder, n_tags: int, normalize: bool):
        super().__init__()
        self.encoder = encoder
        self.normalize = normalize
        self.head = torch.nn.Linear(encoder.config.hidden_size, n_tags)

    def forward(self, input_ids, attention_mask):
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = mean_pool(hidden, attention_mask)
        if self.normalize:
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return torch.sigmoid(self.head(pooled))


def tokenize(tokenizer, titles: list[str]) -> dict[str, torch.Tensor]:
    return tokenizer(titles, truncation=True, max_length=MAX_TITLE_TOKENS, padding=True, return_tensors="pt")


def embed(encoder, tokenizer, titles: list[str]) -> np.ndarray:
    encoder.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(titles), 256):
            inputs = tokenize(tokenizer, titles[start : start + 256])
            hidden = encoder(**inputs).last_hidden_state
            pooled = mean_pool(hidden, inputs["attention_mask"])
            out.append(torch.nn.functional.normalize(pooled, dim=-1).numpy())
    return np.concatenate(out)


def torch_scores(tagger: Tagger, tokenizer, titles: list[str]) -> np.ndarray:
    tagger.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(titles), 256):
            inputs = tokenize(tokenizer, titles[start : start + 256])
            out.append(tagger(inputs["input_ids"], inputs["attention_mask"]).numpy())
    return np.concatenate(out)


def validation_coverage(scores, true_tags, tag_vocabulary) -> tuple[float | None, float | None]:
    try:
        threshold = tune_confidence_threshold(scores, true_tags, tag_vocabulary)
    except ValueError:
        return None, None
    return evaluate(scores, true_tags, tag_vocabulary, threshold).coverage, threshold


# --- embeddings candidate -------------------------------------------------------------------------


def train_embeddings(tag_vocabulary, train, validation) -> tuple[Tagger, dict]:
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    encoder = AutoModel.from_pretrained(ENCODER)
    started = time.perf_counter()
    x_train = embed(encoder, tokenizer, train[0])
    x_validation = embed(encoder, tokenizer, validation[0])
    y_train = MultiLabelBinarizer(classes=tag_vocabulary).fit_transform(train[1])
    print(f"Embedded {len(x_train) + len(x_validation)} Titles in {time.perf_counter() - started:.0f} s")

    best = None
    for c in C_GRID:
        for class_weight in (None, "balanced"):
            head = OneVsRestClassifier(LogisticRegression(C=c, class_weight=class_weight, max_iter=2000), n_jobs=-1)
            head.fit(x_train, y_train)
            coverage, threshold = validation_coverage(head.predict_proba(x_validation), validation[1], tag_vocabulary)
            print(f"  C={c:<4} class_weight={class_weight!s:<9} validation Coverage "
                  f"{'-' if coverage is None else f'{coverage:.1%}'}")
            if coverage is not None and (best is None or coverage > best[0]):
                best = (coverage, c, class_weight, head)
    if best is None:
        raise SystemExit(f"embeddings: no setting reaches {PRECISION_TARGET:.0%} precision on validation")
    coverage, c, class_weight, head = best
    print(f"Best: C={c}, class_weight={class_weight} (validation Coverage {coverage:.1%})")

    tagger = Tagger(encoder, len(tag_vocabulary), normalize=True)
    with torch.no_grad():
        tagger.head.weight.copy_(torch.tensor(np.vstack([e.coef_ for e in head.estimators_]), dtype=torch.float32))
        tagger.head.bias.copy_(torch.tensor(np.concatenate([e.intercept_ for e in head.estimators_]), dtype=torch.float32))
    settings = {"C": c, "class_weight": class_weight, "train_seconds": round(time.perf_counter() - started, 1)}
    return tagger, settings


# --- finetuned candidate --------------------------------------------------------------------------


def train_finetuned(tag_vocabulary, train, validation) -> tuple[Tagger, dict]:
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    tagger = Tagger(AutoModel.from_pretrained(ENCODER), len(tag_vocabulary), normalize=False)
    tag_matrix = torch.tensor(MultiLabelBinarizer(classes=tag_vocabulary).fit_transform(train[1]), dtype=torch.float32)
    rate = tag_matrix.mean(0).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():  # start each Tag at its base rate, as the BERT Model does
        tagger.head.bias.copy_(torch.log(rate / (1 - rate)))

    batches = math.ceil(len(train[0]) / BATCH_SIZE)
    optimizer = torch.optim.AdamW([
        {"params": tagger.encoder.parameters(), "lr": ENCODER_LEARNING_RATE},
        {"params": tagger.head.parameters(), "lr": HEAD_LEARNING_RATE},
    ], weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(WARMUP_FRACTION * EPOCHS * batches), EPOCHS * batches)
    loss_fn = torch.nn.BCELoss()
    generator = torch.Generator().manual_seed(SEED)
    stopping, best_state, best = EarlyStopping(PATIENCE), None, None
    started = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        tagger.train()
        epoch_started, total = time.perf_counter(), 0.0
        for batch in torch.randperm(len(train[0]), generator=generator).split(BATCH_SIZE):
            inputs = tokenize(tokenizer, [train[0][i] for i in batch])
            loss = loss_fn(tagger(inputs["input_ids"], inputs["attention_mask"]), tag_matrix[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        coverage, _ = validation_coverage(torch_scores(tagger, tokenizer, validation[0]), validation[1], tag_vocabulary)
        print(f"  epoch {epoch}: loss {total / batches:.4f}, validation Coverage "
              f"{'-' if coverage is None else f'{coverage:.1%}'} ({time.perf_counter() - epoch_started:.0f} s)", flush=True)
        if stopping.update(coverage):
            best = (coverage, epoch)
            best_state = {k: v.clone() for k, v in tagger.state_dict().items()}
        if stopping.should_stop:
            break
    if best is None:
        raise SystemExit(f"finetuned: no epoch reaches {PRECISION_TARGET:.0%} precision on validation")
    tagger.load_state_dict(best_state)
    print(f"Best epoch: {best[1]} (validation Coverage {best[0]:.1%})")
    return tagger, {"best_epoch": best[1], "epochs_run": epoch, "train_seconds": round(time.perf_counter() - started, 1)}


# --- export and evaluation ------------------------------------------------------------------------


# How the exported model's weights are stored. int8 divides the file and RAM by about 4 but moves
# scores (up to 0.3 on the embeddings candidate with one scale per tensor): the variant is chosen
# on validation Coverage, like any other setting.
VARIANTS = {"fp32": None, "int8": False, "int8-per-channel": True}  # value: per_channel


def export_variants(tagger: Tagger, tokenizer, out_dir: Path) -> None:
    """Export to ONNX (fp32), then quantize the weights to int8 (dynamic quantization), into
    out_dir/<variant>/model.onnx with the tokenizer next to each."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    fp32 = out_dir / "model_fp32.onnx"
    sample = tokenize(tokenizer, ["How do I parse JSON in C#?", "a second title"])
    tagger.eval()
    torch.onnx.export(
        tagger, (sample["input_ids"], sample["attention_mask"]), fp32,
        input_names=["input_ids", "attention_mask"], output_names=["scores"],
        dynamic_axes={"input_ids": {0: "batch", 1: "tokens"}, "attention_mask": {0: "batch", 1: "tokens"},
                      "scores": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    for variant, per_channel in VARIANTS.items():
        variant_dir = out_dir / variant
        variant_dir.mkdir()
        if per_channel is None:
            shutil.copy(fp32, variant_dir / "model.onnx")
        else:
            quantize_dynamic(fp32, variant_dir / "model.onnx", weight_type=QuantType.QInt8, per_channel=per_channel)
        tokenizer.backend_tokenizer.save(str(variant_dir / "tokenizer.json"))
    fp32.unlink()


TRAINERS = {"embeddings": train_embeddings, "finetuned": train_finetuned}


def run(name: str) -> dict:
    print(f"\n=== Candidate: {name} ===")
    tag_vocabulary = load_tag_vocabulary()
    train, validation, test = (load_split(s) for s in ("train", "validation", "test"))
    tagger, settings = TRAINERS[name](tag_vocabulary, train, validation)

    out_dir = STUDY_DIR / name
    tokenizer = AutoTokenizer.from_pretrained(ENCODER)
    export_variants(tagger, tokenizer, out_dir)
    torch_validation = torch_scores(tagger, tokenizer, validation[0])

    variants = {}
    for variant in VARIANTS:
        scores = onnx_scorer(out_dir / variant)(validation[0])
        coverage, threshold = validation_coverage(scores, validation[1], tag_vocabulary)
        variants[variant] = {
            "max_score_drift": round(float(np.abs(scores - torch_validation).max()), 4),
            "validation_coverage": coverage,
            "confidence_threshold": threshold,
            "model_mb": round((out_dir / variant / "model.onnx").stat().st_size / 2**20, 1),
        }
        print(f"  {variant:<17} {variants[variant]}")
    # Highest validation Coverage; on a tie, the smallest file (VARIANTS goes from large to small).
    reaching = [v for v in VARIANTS if variants[v]["validation_coverage"] is not None]
    if not reaching:
        raise SystemExit(f"{name}: no exported variant reaches {PRECISION_TARGET:.0%} precision on validation")
    chosen = max(reaching, key=lambda v: (variants[v]["validation_coverage"], list(VARIANTS).index(v)))
    threshold = variants[chosen]["confidence_threshold"]
    test_metrics = evaluate(onnx_scorer(out_dir / chosen)(test[0]), test[1], tag_vocabulary, threshold)
    for variant in VARIANTS:  # keep only the variant production would ship
        if variant != chosen:
            shutil.rmtree(out_dir / variant)
    for path in (out_dir / chosen).iterdir():
        path.rename(out_dir / path.name)
    (out_dir / chosen).rmdir()

    result = {
        "candidate": name,
        "encoder": ENCODER,
        "settings": settings,
        "variants": variants,
        "chosen_variant": chosen,
        "confidence_threshold": threshold,
        "test": {"precision": test_metrics.precision, "coverage": test_metrics.coverage,
                 "recall": test_metrics.recall, "posts": test_metrics.n_posts},
        "model_mb": variants[chosen]["model_mb"],
    }
    (out_dir / "tag_suggestion.json").write_text(
        json.dumps({"confidence_threshold": threshold, "tag_vocabulary": tag_vocabulary, "study": result}, indent=1),
        encoding="utf-8",
    )
    print(json.dumps(result, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("candidates", nargs="*", choices=list(TRAINERS))
    sys.stdout.reconfigure(encoding="utf-8")
    for name in dict.fromkeys(parser.parse_args().candidates or list(TRAINERS)):
        run(name)


if __name__ == "__main__":
    main()
