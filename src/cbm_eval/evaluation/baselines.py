"""Reference models without a concept bottleneck, scored on the same features and splits as the run's CBM.

``linear_probe`` is the black-box baseline of LaBo (Yang et al., "Language in a Bottle: Language Model
Guided Concept Bottlenecks for Interpretable Image Classification", CVPR 2023) and of most label-free
CBM papers: logistic regression on the frozen backbone features.
"""

from __future__ import annotations

from ..registry import EVALUATION
from .base import Evaluator
from .probes import fit_logistic
from .shift import split_accuracies


@EVALUATION.register("linear_probe")
class LinearProbeEvaluator(Evaluator):
    """Multinomial logistic regression on the run's image features (no concepts), fitted on ``train``.

    The L2 weight is chosen from ``l2`` by accuracy on ``select_split``; ties keep the earlier value.
    Reports ``shift``'s accuracy keys for ``splits`` and the chosen ``l2``. The features are the CBM's
    inputs: cached backbone features, or the fine-tuned encoder's after ``finetune:``. With
    ``instances:`` the probe still reads image-level features. Deviation from LaBo: LaBo binary-searches
    sklearn's ``C`` on val; this searches a fixed grid with L-BFGS on standardized features.
    """

    def __init__(self, l2: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0), select_split: str = "val",
                 splits: tuple[str, ...] = ("val", "test"), steps: int = 200):
        if not l2:
            raise ValueError("`linear_probe.l2` needs at least one L2 weight")
        self.l2, self.select_split, self.splits, self.steps = tuple(l2), select_split, tuple(splits), steps

    def evaluate(self, cbm, ctx):
        train, sel = ctx.split("train"), ctx.split(self.select_split)
        best = None  # (accuracy on select_split, l2, probe)
        for lam in self.l2:
            probe = fit_logistic(train.features.float(), train.labels, ctx.num_classes, l2=lam, steps=self.steps)
            acc = float((probe(sel.features.float()).argmax(1) == sel.labels).float().mean())
            if best is None or acc > best[0]:
                best = (acc, lam, probe)
        _, lam, probe = best
        out = {"l2": float(lam)}
        for s in self.splits:
            fs = ctx.split(s)
            out |= split_accuracies(probe(fs.features.float()).argmax(1), fs, s)
        return out
