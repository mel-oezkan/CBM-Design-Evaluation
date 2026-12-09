"""Per-image concept presence scorers, used by DINO-based filtering and alignment.

``grounding_dino`` runs an open-vocabulary detector; ``oracle`` reads human annotations
(useful as an upper bound and for tests).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..registry import Registry
from ..structures import ConceptSet
from ..utils import atomic_save, rng_preserved, stable_hash
from .common import match_names

if TYPE_CHECKING:
    from ..context import Context

SCORERS: Registry = Registry("concept scorer")


@SCORERS.register("oracle")
class OracleScorer:
    def score(self, concepts: ConceptSet, ctx: "Context", split: str) -> torch.Tensor:
        fs = ctx.split(split)
        if fs.concept_labels is None:
            raise RuntimeError(
                f"The oracle scorer needs concept annotations, which split '{split}' lacks; "
                "use `scorer: grounding_dino`"
            )
        idx = match_names(concepts.names, ctx.dataset.concept_names)
        out = torch.zeros(len(fs), len(concepts))
        for k, j in enumerate(idx):
            if j is not None:
                out[:, k] = fs.concept_labels[:, j]
        return out


@SCORERS.register("grounding_dino")
class GroundingDINOScorer:
    """Max box confidence per concept (``uv sync --extra hf``). Results are cached on disk."""

    def __init__(
        self,
        model: str = "IDEA-Research/grounding-dino-tiny",
        box_threshold: float = 0.25,
        concepts_per_prompt: int = 16,
        batch_size: int = 8,
    ):
        self.model_id, self.box_threshold = model, box_threshold
        self.concepts_per_prompt, self.batch_size = concepts_per_prompt, batch_size
        # Everything that changes the scores (concepts are prompted together in chunks of
        # concepts_per_prompt). batch_size only groups images, so it stays out of the key.
        self.kw = {
            "model": model,
            "box_threshold": box_threshold,
            "concepts_per_prompt": concepts_per_prompt,
        }
        self.detector = None

    def cache_key(self) -> dict:
        return {"name": "grounding_dino", **self.kw}

    def score(self, concepts: ConceptSet, ctx: "Context", split: str) -> torch.Tensor:
        key = {
            "scorer": self.cache_key(),
            "data": ctx.dataset.cache_key(),
            "split": split,
            "concepts": concepts.text_key(),
        }
        path = ctx.cache_dir / "scores" / f"gdino-{split}-{stable_hash(key)}.pt"
        if path.exists():
            return torch.load(path)
        with (
            rng_preserved()
        ):  # loading and running the detector must not shift the run's random draws
            out = self._detect(concepts, ctx, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(out, path)
        return out

    def _detect(self, concepts: ConceptSet, ctx: "Context", split: str) -> torch.Tensor:
        """(N, K) highest box score of each concept in each image of ``split``."""
        from PIL import Image

        from ..grounding import GroundingDINODetector

        if self.detector is None:
            self.detector = GroundingDINODetector(
                self.model_id, self.box_threshold, device=ctx.device
            )
        paths = ctx.split(split).paths
        if not paths or paths[0] is None:
            raise RuntimeError("grounding_dino needs image paths")
        out = torch.zeros(len(paths), len(concepts))
        chunks = [
            list(range(i, min(i + self.concepts_per_prompt, len(concepts))))
            for i in range(0, len(concepts), self.concepts_per_prompt)
        ]
        for start in range(0, len(paths), self.batch_size):
            images = [
                Image.open(p).convert("RGB")
                for p in paths[start : start + self.batch_size]
            ]
            for chunk in chunks:
                names = [concepts.texts[k] for k in chunk]
                for b, dets in enumerate(
                    self.detector.detect(images, [names] * len(images))
                ):
                    for d in dets:
                        if d.label >= 0:
                            k = chunk[d.label]
                            out[start + b, k] = max(out[start + b, k].item(), d.score)
        return out
