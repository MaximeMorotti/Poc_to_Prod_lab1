"""BERT Model: fine-tunes a small BERT encoder as a multi-label classifier (one sigmoid per Tag).

Made to be light enough for Render's free plan:
- a 3-layer encoder (paraphrase-MiniLM-L3-v2) instead of the 12 layers of bert-base;
- a smaller token vocabulary: BERT's most frequent tokens, those of our Posts, and every single
  character, so that a word whose token was removed is still split into known pieces;
- the result is saved for scripts/light_bert.py, which runs it with NumPy alone.

After each epoch the Confidence Threshold is tuned on validation; the epoch with the highest
Coverage is kept, and training stops once Coverage has not improved for PATIENCE epochs.

Usage: uv run --group train scripts/train_bert.py   (torch and transformers are in that group)
"""

import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer

try:
    import torch
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
except ImportError:
    raise SystemExit("torch is only installed for training: uv run --group train scripts/train_bert.py") from None

from evaluation import TUNING_PRECISION, evaluate, tune_confidence_threshold
from light_bert import MAX_SCORE_DRIFT, WordPieceTokenizer, load_light_bert, save_light_bert
from paths import MODEL_FILES
from prepare_data import load_split, load_tag_vocabulary
from report import write_report

ENCODER = "sentence-transformers/paraphrase-MiniLM-L3-v2"
FREQUENT_TOKENS = 12_000  # BERT's token ids are roughly sorted by frequency
EPOCHS = 40  # upper bound; the learning rate decays linearly over all of them
PATIENCE = 5
BATCH_SIZE = 32
ENCODER_LEARNING_RATE = 1e-4
HEAD_LEARNING_RATE = 3e-3
WARMUP_FRACTION = 0.1
SEED = 42


class EarlyStopping:
    """Counts the epochs in a row whose validation Coverage does not beat the best so far.

    An epoch where no Confidence Threshold reaches the precision (Coverage None) counts as no
    improvement.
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


class Tagger(torch.nn.Module):
    """Encoder, mean pooling, one linear output per Tag (logits)."""

    def __init__(self, encoder, n_tags: int):
        super().__init__()
        self.encoder = encoder
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(encoder.config.hidden_size, n_tags)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        real = mask.unsqueeze(-1).to(hidden.dtype)
        return self.head(self.dropout((hidden * real).sum(1) / real.sum(1)))


def prune_vocabulary(encoder, tokenizer, titles: list[str]) -> list[str]:
    """Keep only useful token embeddings, in place; returns the kept tokens in their new order."""
    tokens = tokenizer.convert_ids_to_tokens(range(len(tokenizer)))
    full = WordPieceTokenizer(tokens)
    kept = set(range(FREQUENT_TOKENS)) | {i for title in titles for i in full.encode(title)}
    kept |= {i for i, token in enumerate(tokens) if len(token.removeprefix("##")) == 1}
    kept = [i for i in sorted(kept) if not tokens[i].startswith("[unused")]
    old = encoder.embeddings.word_embeddings.weight.data
    vocabulary = [tokens[i] for i in kept]
    encoder.embeddings.word_embeddings = torch.nn.Embedding.from_pretrained(
        old[kept].clone(), freeze=False, padding_idx=vocabulary.index("[PAD]")
    )
    encoder.config.vocab_size = len(kept)
    print(f"Token vocabulary: {len(kept)} of {len(tokens)} tokens kept")
    return vocabulary


def export_weights(tagger: Tagger) -> dict[str, np.ndarray]:
    """The tagger's weights under light_bert.py's names; matrices are transposed for `x @ weight`."""
    encoder = tagger.encoder
    weights = {
        "words": encoder.embeddings.word_embeddings.weight,
        # One-sentence inputs: the sentence-type embedding is a constant, added to the positions.
        "positions": encoder.embeddings.position_embeddings.weight[:64] + encoder.embeddings.token_type_embeddings.weight[0],
    }

    def add(name: str, module) -> None:
        weights[f"{name}.weight"] = module.weight.T if module.weight.ndim == 2 else module.weight
        weights[f"{name}.bias"] = module.bias

    add("embeddings.norm", encoder.embeddings.LayerNorm)
    for i, layer in enumerate(encoder.encoder.layer):
        for name in ("query", "key", "value"):
            add(f"layer{i}.{name}", getattr(layer.attention.self, name))
        add(f"layer{i}.attention", layer.attention.output.dense)
        add(f"layer{i}.norm1", layer.attention.output.LayerNorm)
        add(f"layer{i}.up", layer.intermediate.dense)
        add(f"layer{i}.down", layer.output.dense)
        add(f"layer{i}.norm2", layer.output.LayerNorm)
    add("head", tagger.head)
    return {name: tensor.detach().cpu().numpy() for name, tensor in weights.items()}


def tagger_scores(tagger: Tagger, tokenizer: WordPieceTokenizer, titles: list[str]) -> np.ndarray:
    tagger.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(titles), 128):
            ids, mask = tokenizer.batch(titles[start : start + 128])
            batches.append(torch.sigmoid(tagger(torch.from_numpy(ids), torch.from_numpy(mask).long())).numpy())
    return np.concatenate(batches)


def train() -> Path:
    torch.manual_seed(SEED)
    precision = TUNING_PRECISION["bert"]
    tag_vocabulary = load_tag_vocabulary()
    train_titles, train_tags = load_split("train")
    validation_titles, validation_tags = load_split("validation")
    tag_matrix = torch.tensor(MultiLabelBinarizer(classes=tag_vocabulary).fit_transform(train_tags), dtype=torch.float32)

    # Eager attention and no pooler: exactly the computation light_bert.py reproduces.
    encoder = AutoModel.from_pretrained(ENCODER, add_pooling_layer=False)
    vocabulary = prune_vocabulary(encoder, AutoTokenizer.from_pretrained(ENCODER), train_titles)
    tokenizer = WordPieceTokenizer(vocabulary)
    tagger = Tagger(encoder, len(tag_vocabulary))
    rate = tag_matrix.mean(0).clamp(1e-4, 1 - 1e-4)
    with torch.no_grad():  # start each Tag at its base rate: from 0.5, training gets stuck
        tagger.head.bias.copy_(torch.log(rate / (1 - rate)))
    print(f"Parameters: {sum(p.numel() for p in tagger.parameters()) / 1e6:.1f} M")

    batches = math.ceil(len(train_titles) / BATCH_SIZE)
    optimizer = torch.optim.AdamW([
        {"params": tagger.encoder.parameters(), "lr": ENCODER_LEARNING_RATE},
        {"params": tagger.head.parameters(), "lr": HEAD_LEARNING_RATE},
    ], weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(WARMUP_FRACTION * EPOCHS * batches), EPOCHS * batches)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(SEED)

    print(f"Training the BERT Model on {len(train_titles)} Posts, {len(tag_vocabulary)} Tags, up to {EPOCHS} epochs...")
    training_started = time.perf_counter()
    stopping, history, best = EarlyStopping(PATIENCE), [], None
    for epoch in range(1, EPOCHS + 1):
        tagger.train()
        started, total = time.perf_counter(), 0.0
        for batch in torch.randperm(len(train_titles), generator=generator).split(BATCH_SIZE):
            ids, mask = tokenizer.batch([train_titles[i] for i in batch])
            loss = loss_fn(tagger(torch.from_numpy(ids), torch.from_numpy(mask).long()), tag_matrix[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item()
        record = {"epoch": epoch, "train_loss": total / batches}
        scores = tagger_scores(tagger, tokenizer, validation_titles)
        coverage = None
        try:
            threshold = tune_confidence_threshold(scores, validation_tags, tag_vocabulary, precision)
        except ValueError:
            pass
        else:
            metrics = evaluate(scores, validation_tags, tag_vocabulary, threshold)
            coverage = metrics.coverage
            record.update(threshold=threshold, precision=metrics.precision, coverage=coverage, recall=metrics.recall)
        record["seconds"] = round(time.perf_counter() - started, 1)
        history.append(record)
        shown = "-" if coverage is None else f"{coverage:.1%}"
        print(f"Epoch {epoch}: loss {record['train_loss']:.4f}, validation Coverage {shown} ({record['seconds']:.0f} s)", flush=True)
        if stopping.update(coverage):
            best = (epoch, {k: v.clone() for k, v in tagger.state_dict().items()})
        if stopping.should_stop:
            break
    if best is None:
        raise SystemExit(f"No epoch reached {precision:.0%} precision on validation: nothing saved")
    epoch, state = best
    tagger.load_state_dict(state)

    settings = {
        "n_layers": encoder.config.num_hidden_layers,
        "n_heads": encoder.config.num_attention_heads,
        "vocabulary": vocabulary,
        "tag_vocabulary": tag_vocabulary,
        "confidence_threshold": 1.0,  # tuned below, on the scores of the saved file
        "training_report": {
            "trained_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "seconds": round(time.perf_counter() - training_started, 1),
            "train_posts": len(train_titles),
            "tags": len(tag_vocabulary),
            "hardware": "CPU",
            "settings": {
                "bert_variant": ENCODER, "batch_size": BATCH_SIZE, "max_epochs": EPOCHS, "patience": PATIENCE,
                "learning_rate": ENCODER_LEARNING_RATE, "max_title_tokens": 32,
            },
            "best_epoch": epoch,
            "history": history,
        },
    }
    path = MODEL_FILES["bert"]
    weights = export_weights(tagger)
    staging = path.with_name("bert_model.new.npz")  # replaces the current model once checked
    save_light_bert(staging, weights, settings)
    scores = load_light_bert(staging).score(validation_titles)
    drift = float(np.abs(scores - tagger_scores(tagger, tokenizer, validation_titles)).max())
    print(f"Largest score difference between torch and NumPy: {drift:.5f}")
    if not drift <= MAX_SCORE_DRIFT:  # also refuses NaN
        raise SystemExit("The NumPy model does not reproduce the trained one: nothing to publish")
    settings["training_report"]["numpy_drift"] = drift
    settings["confidence_threshold"] = tune_confidence_threshold(scores, validation_tags, tag_vocabulary, precision)
    save_light_bert(staging, weights, settings)
    staging.replace(path)
    write_report("bert", load_light_bert(path))
    print(f"Best epoch {epoch}, Confidence Threshold {settings['confidence_threshold']:.4f}")
    print(f"Saved {path} ({path.stat().st_size / 2**20:.1f} MB)")
    return path


if __name__ == "__main__":
    train()
