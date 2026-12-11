"""torchvision VGG (Simonyan & Zisserman, "Very Deep Convolutional Networks for Large-Scale Image
Recognition", ICLR 2015) with ImageNet weights, as a plain CNN backbone for a vanilla concept
bottleneck model.

The features are ``fc7``: the 4096-d output of the second fully connected layer after its ReLU, the
classic VGG image embedding. There are no patch features: the conv maps live in another space
(512-d) than ``fc7``. Frozen for feature caching like every backbone; ``trainable``, so a training
stage with ``finetune:`` can optimize a copy end to end. The fine-tuned copy keeps VGG's own dropout
after ``fc7`` (active only in train mode), as the Inception encoder keeps its dropout. Fine-tuning
augments with Koh et al.'s settings (``backbones.augment``), so VGG and Inception runs are
augmented alike. There is no auxiliary tap (training ``aux:``).
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torchvision import transforms as T

from ..registry import BACKBONES
from ..utils import rng_preserved
from . import augment
from .augment import KOH_BRIGHTNESS, KOH_RATIO, KOH_SATURATION, KOH_SCALE
from .base import Backbone

_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class VGGEncoder(nn.Module):
    """VGG up to ``fc7``: images (B, 3, H, W) -> (B, 4096), followed by the network's own dropout."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.features, self.avgpool = net.features, net.avgpool
        self.head = net.classifier[:6]  # fc6, ReLU, dropout, fc7, ReLU, dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.avgpool(self.features(x)).flatten(1))


@BACKBONES.register("vgg")
class VGGBackbone(Backbone):
    """``model`` is a torchvision VGG (``vgg11`` ... ``vgg19_bn``); ``weights`` a torchvision weights
    name (None: random init), loaded on first use. Images are resized to ``image_size`` squared and
    ImageNet-normalized."""

    trainable = True
    batch_augment = True

    def __init__(
        self,
        model: str = "vgg16",
        weights: str | None = "IMAGENET1K_V1",
        image_size: int = 224,
    ):
        super().__init__()
        self.kw = {"model": model, "weights": weights, "image_size": image_size}
        self.norm = T.Normalize(*_IMAGENET)
        self.dim = 4096
        self._encoder: VGGEncoder | None = None

    def cache_key(self):
        return {"name": "vgg", **self.kw}

    def transform(self):
        size = self.kw["image_size"]
        return T.Compose([T.Resize((size, size)), T.ToTensor(), self.norm])

    def train_transform(self):
        """Koh et al.'s augmentation (after Cui et al., 2018): color jitter, random resized crop, flip."""
        return T.Compose(
            [
                T.ColorJitter(brightness=KOH_BRIGHTNESS, saturation=KOH_SATURATION),
                T.RandomResizedCrop(
                    self.kw["image_size"], scale=KOH_SCALE, ratio=KOH_RATIO
                ),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                self.norm,
            ]
        )

    def augment_batch(self, images, g):
        """``train_transform`` as tensor operations on a decoded batch (see ``backbones.augment``)."""
        return augment.batch_augment(
            images, self.kw["image_size"], self.norm.mean, self.norm.std, g
        )

    @property
    def frozen(self) -> VGGEncoder:
        if self._encoder is None:
            import torchvision

            # built on first use, which may be inside a run: its layers initialize from the global RNG
            # before the weights load over them, which must not shift the run's random draws
            with rng_preserved():
                net = getattr(torchvision.models, self.kw["model"])(
                    weights=self.kw["weights"]
                )
            self._encoder = VGGEncoder(net).eval().requires_grad_(False).to(self.device)
        return self._encoder

    def encoder(self, aux: bool = False) -> nn.Module:
        if aux:
            raise ValueError(
                "The vgg backbone has no auxiliary tap; remove `stages.training.aux`"
            )
        return copy.deepcopy(self.frozen).requires_grad_(True)

    def to(self, device):
        if self._encoder is not None:
            self._encoder.to(device)
        return super().to(device)

    @torch.no_grad()
    def encode_images(self, images):
        return self.frozen(images.to(self.device)).float()
