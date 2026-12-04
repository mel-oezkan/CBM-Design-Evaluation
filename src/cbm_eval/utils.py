from __future__ import annotations

import hashlib
import json
import os
import random
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from .cache import PARTIAL


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def rng_preserved() -> Iterator[None]:
    """Run a block without advancing the global generators ``seed_everything`` seeds (Python, NumPy,
    torch CPU, and CUDA once initialized). Every cache miss runs under it, so that building a cache
    (a ``DataLoader``'s base seed, a network initialized before its weights load) draws nothing a warm
    cache would not: the first run of a config equals every later one. Side work such as W&B
    tracking runs under it too."""
    py, np_state = random.getstate(), np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    )
    with torch.random.fork_rng(devices=devices):
        try:
            yield
        finally:
            random.setstate(py)
            np.random.set_state(np_state)


def rng_state() -> tuple:
    """The global CPU generators that ``seed_everything`` seeds, comparable with ``==``."""
    kind, keys, *rest = np.random.get_state()
    return (
        random.getstate(),
        kind,
        keys.tobytes(),
        tuple(rest),
        torch.get_rng_state().numpy().tobytes(),
    )


def resolve_device(device: str = "auto") -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def stable_hash(obj: Any, n: int = 12) -> str:
    return hashlib.sha1(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:n]


@contextmanager
def atomic_path(path: str | Path) -> Iterator[Path]:
    """A temporary sibling of ``path`` to write to; it replaces ``path`` only if the block finishes. A
    write cut off by a crash or a timeout leaves no file at ``path``, so the next run recomputes instead
    of reading a truncated cache. The name holds a random token, not the process id: containers on a
    shared Modal volume have their own process ids, so two of them can have the same one."""
    path = Path(path)
    tmp = path.with_name(
        f"{path.name}.{uuid.uuid4().hex[:12]}{PARTIAL}"
    )  # os.urandom: no global RNG draw
    try:
        yield tmp
        os.replace(
            tmp, path
        )  # atomic on POSIX: readers see the old file or the whole new one
    finally:
        tmp.unlink(missing_ok=True)


def atomic_save(obj: Any, path: str | Path) -> None:
    """``torch.save`` that never leaves a partial file at ``path`` (see ``atomic_path``)."""
    with atomic_path(path) as tmp:
        torch.save(obj, tmp)


class JsonCache:
    """Tiny on-disk cache for expensive, deterministic-ish calls (LLM responses, KB lookups)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def get(self, key: Any) -> Any | None:
        f = self.path / f"{stable_hash(key, 20)}.json"
        return json.loads(f.read_text())["value"] if f.exists() else None

    def set(self, key: Any, value: Any) -> None:
        f = self.path / f"{stable_hash(key, 20)}.json"
        with atomic_path(f) as tmp:
            tmp.write_text(json.dumps({"key": key, "value": value}, default=str))


def standardize(
    x: torch.Tensor, mean: torch.Tensor | None = None, std: torch.Tensor | None = None
):
    mean = x.mean(0) if mean is None else mean
    std = x.std(0).clamp_min(1e-6) if std is None else std
    return (x - mean) / std, mean, std
