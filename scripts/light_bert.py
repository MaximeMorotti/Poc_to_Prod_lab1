"""A BERT encoder for inference in plain NumPy: only what the BERT Model needs to score Titles.

It replaces torch, transformers, tokenizers and ONNX Runtime in production: NumPy and SciPy are
already there for the Classic Model, so serving the BERT Model adds no dependency. Training still
uses torch (scripts/train_bert.py), which writes the .npz file read here.

The file holds float16 arrays (half the size on disk, computed in float32) and no pickled object:
opening it cannot run code.
"""

import json
import unicodedata
from pathlib import Path

import numpy as np
from scipy.special import erf, expit

from paths import MODEL_NAMES
from suggestion import TrainedModel

MAX_TITLE_TOKENS = 32
SCORING_BATCH_SIZE = 64
LAYER_NORM_EPS = 1e-12
SQRT_2 = np.float32(np.sqrt(2))
MAX_SCORE_DRIFT = 0.02  # accepted between these scores and those of the torch model it was trained as
MAX_WORD_LENGTH = 100  # longer words become [UNK], as in BERT's own tokenizer


# ---------------------------------------------------------------- tokenizer


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    ascii_symbol = 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126
    return ascii_symbol or unicodedata.category(char).startswith("P")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF
            or 0x20000 <= code <= 0x2CEAF or 0x2F800 <= code <= 0x2FA1F)


def split_words(text: str) -> list[str]:
    """BERT uncased's first step: lower case, no accents, punctuation and CJK characters apart."""
    spaced = []
    for char in text:
        if char in "\t\n\r" or unicodedata.category(char) == "Zs":
            spaced.append(" ")
        elif char == "\ufffd" or unicodedata.category(char).startswith("C"):
            continue
        elif _is_cjk(char):
            spaced.append(f" {char} ")
        else:
            spaced.append(char)
    text = unicodedata.normalize("NFD", "".join(spaced)).lower()
    out = []
    for char in text:
        if unicodedata.category(char) == "Mn":
            continue
        out.append(f" {char} " if _is_punctuation(char) else char)
    return "".join(out).split()


class WordPieceTokenizer:
    def __init__(self, vocabulary: list[str]):
        self.ids = {token: i for i, token in enumerate(vocabulary)}
        self.pad, self.unk = self.ids["[PAD]"], self.ids["[UNK]"]
        self.cls, self.sep = self.ids["[CLS]"], self.ids["[SEP]"]

    def _word(self, word: str) -> list[int]:
        """Longest known pieces first; a word with an unknown piece is [UNK]."""
        if len(word) > MAX_WORD_LENGTH:
            return [self.unk]
        pieces, start = [], 0
        while start < len(word):
            for end in range(len(word), start, -1):
                piece = self.ids.get(("##" if start else "") + word[start:end])
                if piece is not None:
                    break
            else:
                return [self.unk]
            pieces.append(piece)
            start = end
        return pieces

    def encode(self, title: str) -> list[int]:
        ids = [piece for word in split_words(title) for piece in self._word(word)]
        return [self.cls, *ids[: MAX_TITLE_TOKENS - 2], self.sep]

    def batch(self, titles: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Token ids padded to the longest Title, and the mask of the real tokens."""
        encoded = [self.encode(title) for title in titles]
        ids = np.full((len(encoded), max(map(len, encoded))), self.pad, dtype=np.int64)
        for row, tokens in enumerate(encoded):
            ids[row, : len(tokens)] = tokens
        mask = np.arange(ids.shape[1]) < np.array([len(tokens) for tokens in encoded])[:, None]
        return ids, mask


# ---------------------------------------------------------------- encoder


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    centred = x - x.mean(-1, keepdims=True)
    variance = np.square(centred).mean(-1, keepdims=True)
    return centred / np.sqrt(variance + np.float32(LAYER_NORM_EPS)) * weight + bias


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


class LightBert:
    """Embeddings, transformer layers, mean pooling, then one sigmoid output per Tag."""

    def __init__(self, weights: dict[str, np.ndarray], n_layers: int, n_heads: int):
        self.w, self.n_layers, self.n_heads = weights, n_layers, n_heads

    def _dense(self, x: np.ndarray, name: str) -> np.ndarray:
        return x @ self.w[f"{name}.weight"] + self.w[f"{name}.bias"]

    def _norm(self, x: np.ndarray, name: str) -> np.ndarray:
        return _layer_norm(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"])

    def _attention(self, x: np.ndarray, mask: np.ndarray, layer: str) -> np.ndarray:
        batch, length, width = x.shape
        size = width // self.n_heads

        def heads(name: str) -> np.ndarray:
            return self._dense(x, f"{layer}.{name}").reshape(batch, length, self.n_heads, size).transpose(0, 2, 1, 3)

        scores = heads("query") @ heads("key").transpose(0, 1, 3, 2) / np.float32(np.sqrt(size))
        scores = np.where(mask[:, None, None, :], scores, np.float32(-1e9))
        return (_softmax(scores) @ heads("value")).transpose(0, 2, 1, 3).reshape(batch, length, width)

    def __call__(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        x = self._norm(self.w["words"][ids] + self.w["positions"][: ids.shape[1]], "embeddings.norm")
        for i in range(self.n_layers):
            layer = f"layer{i}"
            x = self._norm(x + self._dense(self._attention(x, mask, layer), f"{layer}.attention"), f"{layer}.norm1")
            hidden = self._dense(x, f"{layer}.up")
            hidden = np.float32(0.5) * hidden * (1 + erf(hidden / SQRT_2))  # GELU
            x = self._norm(x + self._dense(hidden, f"{layer}.down"), f"{layer}.norm2")
        real = mask[:, :, None].astype(np.float32)
        return expit(self._dense((x * real).sum(1) / real.sum(1), "head"))


# ---------------------------------------------------------------- file


def save_light_bert(path: Path, weights: dict[str, np.ndarray], settings: dict) -> None:
    """settings: n_layers, n_heads, vocabulary, tag_vocabulary, confidence_threshold, training_report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: array.astype(np.float16) for name, array in weights.items()}
    np.savez_compressed(path, settings=np.frombuffer(json.dumps(settings).encode(), dtype=np.uint8), **arrays)


def load_light_bert(path: Path) -> TrainedModel:
    with np.load(path, allow_pickle=False) as file:
        settings = json.loads(file["settings"].tobytes())
        weights = {name: file[name].astype(np.float32) for name in file.files if name != "settings"}
    tokenizer = WordPieceTokenizer(settings["vocabulary"])
    encoder = LightBert(weights, settings["n_layers"], settings["n_heads"])

    def score(titles: list[str]) -> np.ndarray:
        batches = [
            encoder(*tokenizer.batch(titles[start : start + SCORING_BATCH_SIZE]))
            for start in range(0, len(titles), SCORING_BATCH_SIZE)
        ]
        return np.concatenate(batches) if batches else np.empty((0, len(settings["tag_vocabulary"])))

    return TrainedModel(
        name=MODEL_NAMES["bert"],
        tag_vocabulary=settings["tag_vocabulary"],
        confidence_threshold=settings["confidence_threshold"],
        score=score,
        training_report=settings["training_report"],
    )
