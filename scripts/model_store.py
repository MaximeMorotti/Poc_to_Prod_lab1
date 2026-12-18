"""The models in memory. Render's free plan has 512 MB: by default, only one model is loaded.

Setting: MAX_LOADED_MODELS (default 1). With 2, both models stay in memory once used.
"""

import ctypes
import gc
import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from paths import MODEL_NAMES, fingerprint, model_presence
from predict import MODELS
from suggestion import TrainedModel


MAX_WAITING = 10  # requests waiting for their turn; each holds one of the API's 40 threads


class ModelUnavailable(Exception):
    """The requested model cannot answer; the message is shown to the Author."""

    def __init__(self, key: str, reason: str = "n'est pas disponible sur ce serveur"):
        super().__init__(f"Le {MODEL_NAMES[key]} {reason}")


class TooManyWaiting(Exception):
    """Too many predictions are already waiting; the message is shown to the Author."""

    def __init__(self):
        super().__init__("Trop de prédictions en attente. Réessayez dans un instant.")


@dataclass(frozen=True)
class ModelFile:
    path: Path
    sha256: str | None = None  # the expected fingerprint; None for a model trained on this machine


@dataclass(frozen=True)
class LoadedModel:
    path: Path
    mtime: float
    model: TrainedModel


class ModelStore:
    def __init__(self, file_of: Callable[[str], ModelFile | None]):
        """file_of: the file a model must answer with now; None if it has none."""
        self._file_of = file_of
        self._loaded: dict[str, LoadedModel] = {}  # last used last
        self._turn = threading.Lock()
        self._places = threading.Semaphore(MAX_WAITING + 1)  # the request being computed, and those waiting

    def is_loaded(self, key: str) -> bool:
        return key in self._loaded

    @contextmanager
    def use(self, key: str) -> Iterator[TrainedModel]:
        """The model, loaded if needed, for the time of the `with` block.

        One request at a time: a model still computing for another request could not leave the
        memory, and two large batches at once would need twice the RAM. Beyond MAX_WAITING, requests
        are refused: waiting ones would take every thread, and no other route could answer.
        """
        if not self._places.acquire(blocking=False):
            raise TooManyWaiting
        try:
            with self._turn:
                yield self._load(key)
        finally:
            self._places.release()

    def try_out(self, key: str, file: ModelFile) -> None:
        """Load a file that may be served next; raises ModelUnavailable if it cannot be.

        The model's version in service leaves the memory first, as two versions may not fit: the
        next request loads it again, unless the new one is served by then.
        """
        with self._turn:
            self._loaded.pop(key, None)
            self._make_room(key)
            self._loaded[key] = self._read(key, file)

    def _load(self, key: str) -> TrainedModel:
        """The saved model, read again when its file changed.

        While a script replaces the file it can be briefly missing or incomplete: the model already
        in memory keeps answering until the new one loads.
        """
        file = self._file_of(key)
        previous = self._loaded.pop(key, None)
        if previous and file and previous.path == file.path:
            self._loaded[key] = previous  # now the last used
        else:
            previous = None  # another version of the model: never in memory with this one
        try:
            mtime = file.path.stat().st_mtime if file and model_presence(file.path) == "present" else None
        except FileNotFoundError:
            mtime = None
        if mtime is None:
            if previous:
                return previous.model
            raise ModelUnavailable(key)
        if previous and previous.mtime == mtime:
            return previous.model
        self._make_room(key)
        try:
            self._loaded[key] = self._read(key, file)
        except ModelUnavailable:
            if not previous:
                raise
        return self._loaded[key].model

    def _read(self, key: str, file: ModelFile) -> LoadedModel:
        """Opening a model file can run code: one with another fingerprint is never opened."""
        try:
            mtime = file.path.stat().st_mtime
            if file.sha256 and fingerprint(file.path) != file.sha256:
                raise ModelUnavailable(key, "n'a pas été ouvert : son fichier n'a pas l'empreinte attendue")
            return LoadedModel(file.path, mtime, MODELS[key](file.path))
        except ModelUnavailable:
            raise
        except (Exception, SystemExit) as error:  # SystemExit: the loaders', when the file is missing
            raise ModelUnavailable(key, f"n'a pas pu être chargé : {error}") from error

    def _make_room(self, key: str) -> None:
        """Release the models used the longest ago, before loading this one."""
        others = [other for other in self._loaded if other != key]
        kept = max(1, int(os.environ.get("MAX_LOADED_MODELS") or 1)) - 1
        for other in others[: max(0, len(others) - kept)]:
            del self._loaded[other]
        gc.collect()
        if sys.platform == "linux":
            ctypes.CDLL(None).malloc_trim(0)  # give the freed memory back to the system (glibc)
