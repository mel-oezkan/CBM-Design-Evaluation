"""Generation: what the predictor sees for each concept -- a score, an embedding, or a binary bit.

``cross_attention`` also changes how the score is computed: each concept attends over the image's
patch tokens (an instance bag) and reads its score from where it attends.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..registry import GENERATION
from ..structures import Bag
from .base import AlignedConcepts, ConceptLayer, Generation


class ScoreLayer(ConceptLayer):
    represent_uses_x = False

    def __init__(self, in_dim, aligned, **kw):
        super().__init__(in_dim, aligned, **kw)
        self.rep_dim = self.n_concepts

    def represent(self, c_hat, x):
        return c_hat


class LogitScoreLayer(ConceptLayer):
    """The predictor sees concept logits rather than probabilities: Koh et al. (2020) connect f to
    the logits for sequential and joint CBMs. ``c_hat`` stays a probability (so interventions keep
    working). By default the head reads it mapped back with ``logit`` clamped at ``eps``: logits
    past +-logit(1 - eps) (+-13.8 at 1e-6) reach the head clamped and get no task-loss gradient.
    ``raw`` passes the unclamped logits, as Koh et al. do; only intervened values and true targets
    (``independent``) still go through the clamped ``logit``. Either way an intervened 0/1 becomes
    +-logit(1 - eps) instead of Koh et al.'s 5th/95th-percentile logits."""

    represent_uses_x = False

    def __init__(self, in_dim, aligned, eps: float, raw: bool = False, **kw):
        super().__init__(in_dim, aligned, **kw)
        self.rep_dim, self.eps, self.raw = self.n_concepts, eps, raw

    def represent(self, c_hat, x):
        return (
            torch.logit(c_hat, eps=self.eps) if self.target_type == "binary" else c_hat
        )

    def from_logits(self, logits, x, intervene=None):
        if not self.raw or self.target_type != "binary":
            return super().from_logits(logits, x, intervene)
        c_hat = self.activate(logits)
        if intervene is None:
            return c_hat, logits
        c_hat, mask = self.intervened(c_hat, intervene)
        return c_hat, torch.where(mask, self.represent(c_hat, x), logits)


class BagOfConceptsLayer(ConceptLayer):
    """Hard 0/1 concept presence; straight-through gradients during joint training."""

    represent_uses_x = False

    def __init__(self, in_dim, aligned, **kw):
        super().__init__(in_dim, aligned, **kw)
        self.rep_dim = self.n_concepts

    def represent(self, c_hat, x):
        hard = self.binarize(c_hat)
        return hard + c_hat - c_hat.detach()


class EmbeddingLayer(ConceptLayer):
    """Concept Embedding Model: per concept, mix a positive and negative embedding by its probability."""

    def __init__(self, in_dim, aligned, emb_dim: int = 16, **kw):
        super().__init__(in_dim, aligned, **kw)
        self.emb_dim = emb_dim
        self.embed = nn.Linear(in_dim, self.n_concepts * emb_dim * 2)
        self.rep_dim = self.n_concepts * emb_dim

    def rep_params(self):
        return list(self.embed.parameters())

    def represent(self, c_hat, x):
        p = c_hat if self.target_type == "binary" else torch.sigmoid(c_hat)
        e = self.embed(self.normalize(x)).view(
            *x.shape[:-1], self.n_concepts, 2, self.emb_dim
        )
        mixed = p.unsqueeze(-1) * e[..., 0, :] + (1 - p).unsqueeze(-1) * e[..., 1, :]
        return mixed.flatten(-2)


_UNPADDED = (
    "`generation: cross_attention` attends over every patch of an image and needs an unpadded "
    "(N, M, D) bag: use `instances: {name: patches}` (segment sources pad their bags)"
)


class CrossAttentionLayer(ScoreLayer):
    """Each concept attends over an image's (N, M, D) bag of patch tokens and reads its score from
    the patches it attends to:

        alpha[k, m] = softmax_m(cos(q_k, W_K (z_m - mu)) / temperature)
        logit_k     = sum_m alpha[k, m] (w_k . x_m + b_k)

    ``z_m`` is the raw patch token, ``mu`` its training mean, ``x_m`` the standardized token (as in
    every layer), ``q_k`` the concept's query and ``(w_k, b_k)`` its row of ``linear``. ``W_K`` starts
    as the identity, so text queries start as the cosine between the text embedding and the
    *centered* patch token ``z_m - mu`` (the raw token when ``standardize`` is off). Centering removes
    the component all patches share (large in CLIP), so the map differs from the zero-shot cosine.
    The logits are per image (N, K), so the predictor sees one vector per image; ``alpha`` is the
    concept's map (``attention``). Padded bags are refused: the softmax would attend to padding.
    """

    pools_instances = True

    def __init__(
        self,
        in_dim: int,
        aligned: AlignedConcepts,
        queries: torch.Tensor,
        train_queries: bool = True,
        key_proj: bool = True,
        temperature: float = 0.05,
        **kw,
    ):
        super().__init__(in_dim, aligned, **kw)
        if queries.shape != (self.n_concepts, in_dim):
            raise ValueError(
                f"cross_attention queries are {tuple(queries.shape)}; expected (K, D) = "
                f"({self.n_concepts}, {in_dim}), concept embeddings in backbone space"
            )
        self.temperature = temperature
        self.queries = nn.Parameter(
            queries.float().clone(), requires_grad=train_queries and not self.frozen
        )
        self.keys = nn.Linear(in_dim, in_dim, bias=False) if key_proj else None
        if self.keys is not None:
            with torch.no_grad():
                self.keys.weight.copy_(torch.eye(in_dim))
            self.keys.requires_grad_(not self.frozen)

    def _similarity(self, x_norm: torch.Tensor) -> torch.Tensor:
        """(N, M, D) standardized tokens -> (N, M, K) key-query cosine / temperature."""
        if x_norm.dim() != 3:
            raise ValueError(_UNPADDED + f"; it got shape {tuple(x_norm.shape)}")
        keys = x_norm * self.x_std  # z - mu (raw z when standardize is off)
        if self.keys is not None:
            keys = self.keys(keys)
        sim = F.normalize(keys, dim=-1) @ F.normalize(self.queries, dim=-1).T
        return sim / self.temperature

    def _attention(self, x_norm: torch.Tensor) -> torch.Tensor:
        """(N, M, D) standardized tokens -> (N, M, K) attention, softmax over M."""
        return self._similarity(x_norm).softmax(1)

    def attention(self, x: torch.Tensor) -> torch.Tensor:
        return self._attention(self.normalize(x))

    def log_attention_from_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self._similarity(x_norm).log_softmax(1)

    def _raw_scores(self, x_norm: torch.Tensor) -> torch.Tensor:
        """(N, M, D) -> (N, K) attention-weighted patch scores, before dropout and calibration."""
        return (self._attention(x_norm) * self.linear(x_norm)).sum(1)

    def logits_from_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.dropout is None:
            return (self._raw_scores(x_norm) - self.c_mean) / self.c_std
        alpha = self._attention(
            x_norm
        )  # the attention sees every feature; only the readout drops
        raw = (alpha * self.linear(self.dropout(x_norm))).sum(1)
        return (raw - self.c_mean) / self.c_std

    @torch.no_grad()
    def calibrate(self, x: torch.Tensor, bag: Bag | None = None) -> None:
        if self.target_type not in ("continuous", None):
            return
        if bag is not None and bag.padded:
            raise ValueError(_UNPADDED + "; this bag is padded")
        raw = torch.cat(
            [
                self._raw_scores(self.normalize(x[i : i + 256]))
                for i in range(0, len(x), 256)
            ]
        )
        self.c_mean.copy_(raw.mean(0))
        self.c_std.copy_(raw.std(0).clamp_min(1e-6))

    def concept_params(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]


class _LinearOptions(Generation):
    """Options of the x -> c linear layer, shared by every variant: ``dropout`` on its input while
    training, ``standardize`` (z-score the features with training statistics, or use them raw) and
    ``init_std`` (truncated-normal weights; None: PyTorch's default). Koh et al. (2020) use 0.5,
    raw features and 0.1."""

    def __init__(
        self,
        dropout: float = 0.0,
        standardize: bool = True,
        init_std: float | None = None,
    ):
        self.dropout, self.standardize, self.init_std = dropout, standardize, init_std

    @property
    def layer_kw(self) -> dict:
        return {
            "dropout": self.dropout,
            "standardize": self.standardize,
            "init_std": self.init_std,
        }


@GENERATION.register("scores")
class Scores(_LinearOptions):
    """Concept probabilities (binary targets) or scores (continuous) into the predictor. ``dropout``,
    ``standardize`` and ``init_std`` configure the x -> c linear layer, as for every generation."""

    def build(self, in_dim: int, aligned: AlignedConcepts) -> ConceptLayer:
        return ScoreLayer(in_dim, aligned, **self.layer_kw)


@GENERATION.register("logits")
class LogitScores(_LinearOptions):
    """Concept logits into the predictor (Koh et al.'s sequential and joint CBMs); see ``LogitScoreLayer``.
    ``raw``: the head reads the unclamped concept logits (default False keeps the clamp at ``eps``).
    ``dropout``, ``standardize`` and ``init_std`` configure the x -> c linear layer."""

    def __init__(self, eps: float = 1e-6, raw: bool = False, **kw):
        super().__init__(**kw)
        self.eps, self.raw = eps, raw

    def build(self, in_dim, aligned):
        return LogitScoreLayer(in_dim, aligned, self.eps, self.raw, **self.layer_kw)


@GENERATION.register("boc")
class BagOfConcepts(_LinearOptions):
    """Hard 0/1 concepts into the predictor, with straight-through gradients in joint training."""

    def build(self, in_dim, aligned):
        return BagOfConceptsLayer(in_dim, aligned, **self.layer_kw)


@GENERATION.register("embeddings")
class Embeddings(_LinearOptions):
    """CEM-style concept embeddings of ``emb_dim`` per concept, mixed by the concept's probability."""

    def __init__(self, emb_dim: int = 16, **kw):
        super().__init__(**kw)
        self.emb_dim = emb_dim

    def build(self, in_dim, aligned):
        return EmbeddingLayer(in_dim, aligned, self.emb_dim, **self.layer_kw)


@GENERATION.register("cross_attention")
class CrossAttention(_LinearOptions):
    """Concept scores from per-concept cross-attention over patch tokens (see ``CrossAttentionLayer``);
    the predictor sees the scores, as with ``scores``. Needs ``instances: {name: patches}`` and an
    image-level predictor (``dense``, ``sparse``), since the layer pools the bag itself.

    ``queries: text`` starts each query from the concept's embedding in backbone space (the text
    encoder of a CLIP backbone, or ``ConceptSet.vectors``); ``learned`` draws them at random.
    ``train_queries`` and ``key_proj`` (a D x D key map, identity at start) make the attention
    trainable; with both off, the map is the fixed cosine between text and centered patch tokens. ``temperature`` sharpens the
    softmax over patches. Only the concept and task losses train the attention, unless the training
    stage steers it to the annotated parts (``training: sequential_steered``).

    Related to the Concept Transformer (Rigotti et al., ICLR 2022), which also scores concepts by
    cross-attention over patch tokens; here the backbone stays frozen, the queries can start from
    text, and part supervision of the attention is optional.
    """

    pools_instances = True

    def __init__(
        self,
        queries: str = "text",
        train_queries: bool = True,
        key_proj: bool = True,
        temperature: float = 0.05,
        **kw,
    ):
        if queries not in ("text", "learned"):
            raise ValueError(f"Unknown queries '{queries}' (use text or learned)")
        super().__init__(**kw)
        self.queries, self.train_queries, self.key_proj, self.temperature = (
            queries,
            train_queries,
            key_proj,
            temperature,
        )
        self.needs_text = queries == "text"

    def build(self, in_dim, aligned, text=None):
        if self.queries == "text":
            if text is None:
                raise RuntimeError(
                    "`generation: {name: cross_attention, queries: text}` needs the concepts' text "
                    "embeddings; build it with PipelineBuilder.build_layer, or use `queries: learned`"
                )
            q = text
        else:
            q = torch.randn(len(aligned.concepts), in_dim)
        return CrossAttentionLayer(
            in_dim,
            aligned,
            q,
            self.train_queries,
            self.key_proj,
            self.temperature,
            **self.layer_kw,
        )
