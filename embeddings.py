"""Deterministic, 100% offline text embeddings for the local vector store.

No model download, no ONNX runtime, no cloud call: Unicode-aware hashed
word/char n-gram features are L2-normalised so a FAISS ``IndexFlatIP`` search
is exactly cosine similarity. Works identically with Wi-Fi off and for every
Indian script in the language registry.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Dict, Iterable

import numpy as np

DIM = 384


def _features(text: str) -> Iterable[tuple]:
    """Yield (feature, weight) pairs from a normalised string."""
    normalised = unicodedata.normalize("NFKC", str(text or "")).lower()
    words = re.findall(r"\w+", normalised, flags=re.UNICODE)
    if not words:
        return
    for word in words:
        yield ("w:" + word, 2.0)
        if len(word) >= 3:
            padded = "^" + word + "$"
            for i in range(len(padded) - 2):
                yield ("c:" + padded[i : i + 3], 0.55)
    for a, b in zip(words, words[1:]):
        yield ("b:" + a + "_" + b, 1.1)


def _bucket(feature: str) -> tuple:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    number = int.from_bytes(digest, "little")
    return number % DIM, (1.0 if number & 0x100 else -1.0)


def embed(text: str) -> np.ndarray:
    """Return a float32, L2-normalised embedding vector of length DIM."""
    values: Dict[int, float] = {}
    for feature, weight in _features(text):
        index, sign = _bucket(feature)
        values[index] = values.get(index, 0.0) + sign * weight
    vector = np.zeros(DIM, dtype=np.float32)
    if values:
        for index, value in values.items():
            vector[index] = value
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
    return vector


def document_text(record: Dict) -> str:
    """Text used to embed a record. The cue is repeated to weigh it highest."""
    cue = record.get("communication_cue", "")
    return " ".join([cue, cue, cue, record.get("context", ""), record.get("calm_response", "")])


def embed_record(record: Dict) -> np.ndarray:
    return embed(document_text(record))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def normalise_cue(text: str) -> str:
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", str(text or "")).lower(), flags=re.UNICODE).strip()


def exact(a: str, b: str) -> bool:
    left, right = normalise_cue(a), normalise_cue(b)
    return bool(left) and (left == right or (len(left) > 8 and len(right) > 8 and (left in right or right in left)))


def magnitude(vector: np.ndarray) -> float:
    return math.sqrt(float(np.dot(vector, vector)))
