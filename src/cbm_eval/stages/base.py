"""One interface per stage. Each registered variant implements exactly one of these."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Literal

import torch
from torch import nn

from ..structures import Bag, ConceptSet

if TYPE_CHECKING:
    from ..context import Context

TargetType = Literal["binary", "continuous"]


class Discovery(ABC):
    """Proposes a candidate concept set."""

    @abstractmethod
    def discover(self, ctx: "Context") -> ConceptSet: ...


class Filter(ABC):
    """Prunes a concept set. Filters are chained in config order."""

    @abstractmethod
    def filter(self, concepts: ConceptSet, ctx: "Context") -> ConceptSet: ...


@dataclass
class AlignedConcepts:
    """How concept neurons are tied to concept semantics.

    Either via supervision targets (``targets_fn``) or by construction (``init_weight`` + ``frozen``).
    """

    concepts: ConceptSet
    target_type: TargetType | None = None
    targets_fn: Callable[[str], torch.Tensor] | None = None
    init_weight: torch.Tensor | None = None  # (K, D) in backbone feature space
    frozen: bool = False
    _cache: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)

    @property
    def has_targets(self) -> bool:
        return self.targets_fn is not None

    def targets(self, split: str) -> torch.Tensor | None:
        if self.targets_fn is None:
            return None
        if split not in self._cache:
            self._cache[split] = self.targets_fn(split).float()
        return self._cache[split]


class Alignment(ABC):
    @abstractmethod
    def fit(self, concepts: ConceptSet, ctx: "Context") -> AlignedConcepts: ...


def instance_rows(x: torch.Tensor, bag: Bag | None = None) -> torch.Tensor:
    """(N, D) features as they are; (N, M, D) instance bags -> the (n_real, D) real instances."""
    if x.dim() == 2:
        return x
    return bag.rows(x) if bag is not None else x.flatten(0, -2)


class ConceptLayer(nn.Module):
    """Backbone features -> concept predictions ``c_hat`` (in target space) -> predictor input.

    Subclasses (one per Generation variant) only decide how ``c_hat`` becomes the representation.
    Inputs are (N, D) image features or (N, M, D) instance bags; everything broadcasts over M.

    The x -> c linear layer reads features standardized with training statistics (``standardize``)
    or raw, through ``dropout`` while training; ``init_std`` draws its weights from a normal
    truncated at +-2 std (None: PyTorch's default init). An alignment's ``init_weight`` takes precedence.
    """

    def __init__(
        self,
        in_dim: int,
        aligned: AlignedConcepts,
        dropout: float = 0.0,
        standardize: bool = True,
        init_std: float | None = None,
    ):
        super().__init__()
        k = len(aligned.concepts)
        self.n_concepts, self.target_type = k, aligned.target_type
        self.linear = nn.Linear(in_dim, k)
        self.dropout = (
            nn.Dropout(dropout) if dropout else None
        )  # none at all at 0: no RNG draws
        self.standardize = standardize
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.register_buffer("c_mean", torch.zeros(k))
        self.register_buffer("c_std", torch.ones(k))
        self.frozen = aligned.frozen
        if aligned.init_weight is not None:
            w = aligned.init_weight.float()
            with torch.no_grad():
                self.linear.weight.copy_(
                    w / w.norm(dim=1, keepdim=True).clamp_min(1e-8)
                )
                self.linear.bias.zero_()
        elif init_std is not None:
            nn.init.trunc_normal_(
                self.linear.weight, std=init_std, a=-2 * init_std, b=2 * init_std
            )
        if self.frozen:
            self.linear.requires_grad_(False)

    rep_dim: int
    represent_uses_x: bool = True  # False when ``represent`` ignores ``x`` (training then drops the features)
    pools_instances: bool = (
        False  # True when the layer pools an (N, M, D) bag into (N, K) logits itself
    )

    def fit_input_stats(self, x: torch.Tensor, bag: Bag | None = None) -> None:
        if not self.standardize:
            return
        x = instance_rows(x, bag)
        self.x_mean.copy_(x.mean(0))
        self.x_std.copy_(x.std(0).clamp_min(1e-6))

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor, bag: Bag | None = None) -> None:
        """Standardize untrained (frozen / target-free) concept scores using training statistics."""
        if self.target_type == "continuous" or self.target_type is None:
            raw = self.linear(self.normalize(instance_rows(x, bag)))
            self.c_mean.copy_(raw.mean(0))
            self.c_std.copy_(raw.std(0).clamp_min(1e-6))

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def concept_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Raw per-concept scores; works on (N, D) features and (N, P, D) patch features alike."""
        return self.logits_from_normalized(self.normalize(x))

    def logits_from_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """``concept_logits`` of features already passed through ``normalize`` (training normalizes
        frozen features once). Override this, not ``concept_logits``, to change the scores."""
        if self.dropout is not None:
            x_norm = self.dropout(x_norm)
        return (self.linear(x_norm) - self.c_mean) / self.c_std

    def activate(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(logits) if self.target_type == "binary" else logits

    def concept_params(self) -> list[nn.Parameter]:
        return [p for p in self.linear.parameters() if p.requires_grad]

    def rep_params(self) -> list[nn.Parameter]:
        """Parameters that shape the representation but are not concept predictors (e.g. CEM embeddings)."""
        return []

    @abstractmethod
    def represent(self, c_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor: ...

    def forward(
        self,
        x: torch.Tensor,
        intervene: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """``intervene = (mask, values)`` replaces concept predictions (see ``intervened``)."""
        return self.from_logits(self.concept_logits(x), x, intervene)

    def from_logits(
        self,
        logits: torch.Tensor,
        x: torch.Tensor | None,
        intervene: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """``(c_hat, representation)`` from concept logits. ``forward`` and the training stages compose
        the layer through this method. Override it only when the representation needs the logits
        themselves, which ``activate`` can lose (``logits: {raw: true}``); otherwise override ``represent``."""
        c_hat = self.activate(logits)
        if intervene is not None:
            c_hat, _ = self.intervened(c_hat, intervene)
        return c_hat, self.represent(c_hat, x)

    def intervened(
        self, c_hat: torch.Tensor, intervene: tuple[torch.Tensor, torch.Tensor]
    ):
        """``(c_hat with intervene = (mask, values) applied, mask)``. On instance bags, an image-level
        (N, K) mask or value applies to every instance of the image."""
        mask, values = intervene
        if c_hat.dim() == 3:
            mask = mask[:, None] if mask.dim() == 2 else mask
            values = values[:, None] if values.dim() == 2 else values
        return torch.where(mask, values.to(c_hat), c_hat), mask

    def binarize(self, c_hat: torch.Tensor) -> torch.Tensor:
        return (c_hat > (0.5 if self.target_type == "binary" else 0.0)).float()

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        """(N, M, D) bag -> (N, M, K): where each concept looks. Only layers with ``pools_instances``
        define it; localization evaluators read it in place of per-instance concept scores."""
        raise NotImplementedError(
            f"{type(self).__name__} scores each instance; it has no attention map"
        )

    def log_attention_from_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Log of ``attention`` for features already passed through ``normalize``, computed without
        underflow; a training stage with ``needs_attention`` puts its loss on it."""
        raise NotImplementedError(
            f"{type(self).__name__} scores each instance; it has no attention map"
        )


class Generation(ABC):
    """Chooses the concept representation passed to the predictor (scalar, embedding, binary).

    ``pools_instances``: the layer pools instance bags itself, so it needs ``instances:`` and an
    image-level predictor. ``needs_text``: ``build`` takes ``text``, the (K, D) concept embeddings in
    backbone space (``ConceptSet.vectors``, else the backbone's text encoder), from ``PipelineBuilder``.
    """

    pools_instances: bool = False
    needs_text: bool = False

    @abstractmethod
    def build(
        self, in_dim: int, aligned: AlignedConcepts, text: torch.Tensor | None = None
    ) -> ConceptLayer:
        """``text``: (K, D) concept embeddings, passed only when ``needs_text`` is set; build the
        layer through ``PipelineBuilder.build_layer`` so that it is."""


class PredictorHead(nn.Module):
    """Concept representation (+ optionally raw features) -> class logits.

    ``optimizer``/``lr`` override the training stage's ``optimizer``/``lr`` for this head's parameters
    (sparse heads need plain SGD so the proximal step is a true proximal-gradient update).
    ``bag`` is set when inputs are (N, M, ·) instance bags; only bag-aware heads pool over M.
    """

    optimizer: str | None = None  # None: the training stage's optimizer
    lr: float | None = None
    uses_features: bool = (
        True  # False when ``forward`` ignores ``x_norm`` (training then passes None)
    )

    def forward(
        self, rep: torch.Tensor, x_norm: torch.Tensor, bag: Bag | None = None
    ) -> torch.Tensor:
        raise NotImplementedError

    def phases(self) -> list[list[nn.Parameter]]:
        """Parameter groups fitted one after another (most heads have a single phase)."""
        return [list(self.parameters())]

    def penalty(self) -> torch.Tensor:
        return torch.zeros(())

    def proximal_step(self) -> None:
        """Called after each optimizer step (sparse heads soft-threshold here)."""

    def stats(self) -> dict[str, float]:
        return {}


class Predictor(ABC):
    supports_bags: bool = (
        False  # True when the head pools an instance axis (needed with `instances:`)
    )
    reads_features: bool = (
        False  # True when the head also reads the raw features (``residual``)
    )

    @abstractmethod
    def build(self, rep_dim: int, num_classes: int, feat_dim: int) -> PredictorHead: ...


class Training(ABC):
    """Fits the concept layer and predictor head; returns a log of training metrics.

    ``trains_backbone``: when True, ``PipelineBuilder`` passes ``encoder`` (a trainable copy of the
    backbone's image encoder, see ``Backbone.encoder``) and the stage fits it end to end on images
    from ``ctx.image_split``; afterwards the run's inputs are that encoder's features.
    ``num_workers`` is the dataloader width for those images.
    ``needs_aux``: when True, the stage reads the backbone's auxiliary tap (``Backbone.aux_dim``,
    ``ctx.aux_features``) and ``encoder`` carries it (``Backbone.encoder(aux=True)``).
    ``needs_batch_augment``: when True, the stage augments decoded image batches with the backbone's
    ``augment_batch`` (``Backbone.batch_augment``).
    ``needs_attention``: when True, the stage trains the concept layer's attention map, so it needs a
    generation that attends over patches (``Generation.pools_instances``).
    """

    trains_backbone: bool = False
    needs_aux: bool = False
    needs_batch_augment: bool = False
    needs_attention: bool = False
    num_workers: int = 0

    @abstractmethod
    def fit(
        self,
        layer: ConceptLayer,
        head: PredictorHead,
        aligned: AlignedConcepts,
        ctx: "Context",
        encoder: nn.Module | None = None,
    ) -> dict[str, float]: ...
