"""Backbone interface: frozen image encoders, optionally with a text tower in the same space.

Backbones with ``trainable = True`` can also hand out a fine-tunable copy of their image encoder
(``encoder()``), which a training stage with ``finetune:`` optimizes end to end; the backbone
itself, and its cached features, stay frozen.

Backbones with an ``aux_dim`` also expose an auxiliary feature tap on an intermediate layer
(``encode_aux``), which a training stage with ``aux:`` uses for Koh et al.'s auxiliary concept head.

Backbones with ``batch_augment = True`` also augment whole batches of decoded images on the training
device (``augment_batch``), which fine-tuning with ``finetune: {input: decoded}`` uses instead of
``train_transform`` in the dataloader workers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable

import torch


class Backbone(ABC):
    dim: int
    patch_grid: int | None = (
        None  # side length of the patch grid, if patch features are available
    )
    has_text: bool = False
    trainable: bool = False  # True if ``encoder()`` returns a fine-tunable copy (training ``finetune:``)
    aux_dim: int | None = (
        None  # width of the auxiliary feature tap (training ``aux:``), if there is one
    )
    batch_augment: bool = (
        False  # True if ``augment_batch`` exists (finetune ``input: decoded``)
    )

    def __init__(self) -> None:
        self.device = torch.device("cpu")

    @abstractmethod
    def cache_key(self) -> dict[str, Any]: ...

    def text_key(self) -> dict[str, Any]:
        """What changes ``encode_text`` beyond ``cache_key()`` (e.g. a prompt template); empty if nothing.
        Caches built from text embeddings add it to their key under its own entry (``"text"``), so its
        names may repeat ``cache_key()``'s; image-feature caches don't need it."""
        return {}

    def transform(self) -> Callable | None:
        return None

    def train_transform(self) -> Callable | None:
        """Transform for images seen while fine-tuning (augmentation); defaults to ``transform()``."""
        return self.transform()

    def augment_batch(self, images, g: torch.Generator) -> torch.Tensor:
        """Decoded uint8 images (``backbones.augment.PaddedImages``, or a list [(3, H_i, W_i)]) -> (B, ...)
        encoder inputs on the images' device,
        augmented like ``train_transform`` (same distributions, not the same pixels), with every random
        draw taken from ``g``."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot augment decoded batches (batch_augment = False)"
        )

    def encoder(self, aux: bool = False) -> torch.nn.Module:
        """A fresh, trainable copy of the image encoder: ``transform()``-ed images (B, ...) -> (B, D),
        equal to ``encode_images`` in eval mode. With ``aux`` it also carries the auxiliary tap:
        ``forward_aux(images) -> ((B, D), (B, aux_dim))`` from one pass, equal to ``encode_aux`` in eval mode."""
        raise NotImplementedError(
            f"{type(self).__name__} cannot be fine-tuned (trainable = False)"
        )

    def to(self, device: torch.device) -> "Backbone":
        self.device = device
        return self

    @abstractmethod
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """(B, ...) -> (B, D) global image features."""

    def encode_patches(self, images: torch.Tensor) -> torch.Tensor:
        """(B, ...) -> (B, P, D) patch features in the same space as ``encode_images``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not provide patch features"
        )

    def encode_aux(self, images: torch.Tensor) -> torch.Tensor:
        """(B, ...) -> (B, aux_dim) features of the auxiliary tap (see ``aux_dim``)."""
        raise NotImplementedError(
            f"{type(self).__name__} has no auxiliary feature tap (aux_dim is None)"
        )

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """list[str] -> (T, D) text embeddings in the image feature space."""
        raise NotImplementedError(f"{type(self).__name__} has no text encoder")
