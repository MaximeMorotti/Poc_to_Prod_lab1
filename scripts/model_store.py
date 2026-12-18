"""The models in memory. Render's free plan has 512 MB: by default, only one model is loaded.

Setting: MAX_LOADED_MODELS (default 1). With 2, both models stay in memory once used.
"""

import ctypes
import gc
import os
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from paths import MODEL_FILES, MODEL_NAMES, model_presence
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


class ModelStore:
    def __init__(self):
        self._loaded: dict[str, tuple[float, TrainedModel]] = {}  # key -> (file's mtime, model), last used last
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

    def _load(self, key: str) -> TrainedModel:
        """The saved model, read again when its file changed.

        While a script replaces the file it can be briefly missing or incomplete: the model already
        in memory keeps answering until the new one loads.
        """
        previous = self._loaded.pop(key, None)
        if previous:
            self._loaded[key] = previous  # now the last used
        try:
            mtime = MODEL_FILES[key].stat().st_mtime if model_presence(key) == "present" else None
        except FileNotFoundError:
            mtime = None
        if mtime is None:
            if previous:
                return previous[1]
            raise ModelUnavailable(key)
        if previous and previous[0] == mtime:
            return previous[1]
        self._make_room(key)
        try:
            self._loaded[key] = (mtime, MODELS[key]())
        except (Exception, SystemExit) as error:  # SystemExit: the loaders', when the file is missing
            if not previous:
                raise ModelUnavailable(key, f"n'a pas pu être chargé : {error}") from error
            return previous[1]
        return self._loaded[key][1]

    def _make_room(self, key: str) -> None:
        """Release the models used the longest ago, before loading this one."""
        others = [other for other in self._loaded if other != key]
        kept = max(1, int(os.environ.get("MAX_LOADED_MODELS") or 1)) - 1
        released = others[: max(0, len(others) - kept)]
        for other in released:
            del self._loaded[other]
        if released:
            gc.collect()
            if sys.platform == "linux":
                ctypes.CDLL(None).malloc_trim(0)  # give the freed memory back to the system (glibc)
