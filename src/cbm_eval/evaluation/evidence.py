"""Photo or species: does a concept prediction follow the image or the image's class?

CUB's class-level concept labels are a majority vote per species, copied to every image. Where a
worker saw the part and disagreed with the vote, the two labels conflict, and a model that
recognises the species first predicts the species label. The metrics are computed over visible
(image, concept) pairs (``ConceptEvidence.visible``), with ``c_hat >= 0.5``:

* ``<split>.photo_error`` / ``<split>.species_error``: error against the image's own annotation /
  against the class vote.
* ``<split>.conflict_rate``: share of visible pairs where the two labels differ.
* ``<split>.follow_photo``: on those conflicts, the share of predictions that match the photo
  (1 = follows the image, 0 = follows the species). ``follow_photo_absent`` restricts it to
  conflicts where the class says present and the photo absent, ``follow_photo_present`` to the
  reverse.

Only defined for binary concept layers whose concepts all match the dataset's annotations, on
datasets that implement ``concept_evidence`` (CUB); otherwise it reports nothing.
"""

from __future__ import annotations

import torch

from ..registry import EVALUATION
from ..stages.common import match_names
from .base import Evaluator


def _share(hit: torch.Tensor, mask: torch.Tensor) -> float:
    n = int(mask.sum())
    return float((hit & mask).sum()) / n if n else float("nan")


@EVALUATION.register("evidence")
class EvidenceEvaluator(Evaluator):
    needs_concept_labels = True

    def __init__(self, splits: tuple[str, ...] = ("test",)):
        self.splits = splits

    def evaluate(self, cbm, ctx):
        if cbm.model.layer.target_type != "binary":
            return {}
        out: dict[str, float] = {}
        for s in self.splits:
            dataset, split = ctx.source(s)
            ev = dataset.concept_evidence(split)
            idx = match_names(cbm.concepts.names, dataset.concept_names)
            if ev is None or any(i is None for i in idx):
                continue
            photo, vis, species = (
                ev.photo[:, idx],
                ev.visible[:, idx],
                ev.species[:, idx],
            )
            pred = cbm.image_concepts(*ctx.inputs(s)) >= 0.5
            conflict = vis & (photo != species)
            out[f"{s}.photo_error"] = _share(pred != photo, vis)
            out[f"{s}.species_error"] = _share(pred != species, vis)
            out[f"{s}.conflict_rate"] = _share(conflict, vis)
            out[f"{s}.follow_photo"] = _share(pred == photo, conflict)
            out[f"{s}.follow_photo_absent"] = _share(pred == photo, conflict & species)
            out[f"{s}.follow_photo_present"] = _share(
                pred == photo, conflict & ~species
            )
        return out
