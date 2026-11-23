"""torchvision EfficientNets with ImageNet weights (Tan & Le, "EfficientNet: Rethinking Model Scaling
for Convolutional Neural Networks", ICML 2019): a light, fine-tunable stand-in for Koh et al.'s
Inception-v3.

EfficientNet-B0 at 224 px costs about 0.4 GFLOPs per image against Inception-v3's 5.7 at 299 px, and
has 5.3M parameters against 24M, so fine-tuning (training ``finetune:``) is far cheaper. Patch
features are the final conv map (7x7 at 224 px). There is no auxiliary tap (``aux_dim`` None), so
configs with training ``aux:`` must drop it.
"""

from __future__ import annotations

import copy

import torch
from torch import nn
from torchvision import transforms as T

from ..registry import BACKBONES
from ..utils import rng_preserved
from .augment import KOH_BRIGHTNESS, KOH_RATIO, KOH_SATURATION, KOH_SCALE, koh_augment
from .base import Backbone

_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_DIMS = {"efficientnet_b0": 1280, "efficientnet_b1": 1280, "efficientnet_b2": 1408, "efficientnet_b3": 1536,
         "efficientnet_b4": 1792, "efficientnet_b5": 2048, "efficientnet_b6": 2304, "efficientnet_b7": 2560,
         "efficientnet_v2_s": 1280, "efficientnet_v2_m": 1280, "efficientnet_v2_l": 1280}


class EfficientNetEncoder(nn.Module):
    """EfficientNet up to the pooled features, with the network's own classifier dropout (active only
    in train mode, i.e. while fine-tuning)."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.features, self.dropout = net.features, net.classifier[0]

    def patches(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(2).transpose(1, 2)  # (B, P, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.patches(x).mean(1))  # (B, D)


@BACKBONES.register("efficientnet")
class EfficientNetBackbone(Backbone):
    """``model`` is a torchvision builder name (``efficientnet_b0`` ... ``efficientnet_v2_l``);
    ``weights`` a name of its weights enum. Weights load on first use. Eval images are resized to
    ``image_size`` squared; training images get Koh et al.'s augmentation (``train_transform``)."""

    trainable = True
    batch_augment = True

    def __init__(self, model: str = "efficientnet_b0", weights: str | None = "IMAGENET1K_V1", image_size: int = 224):
        super().__init__()
        if model not in _DIMS:
            raise ValueError(f"Unknown EfficientNet '{model}'; set `backbone.model` to one of {sorted(_DIMS)}")
        self.kw = {"model": model, "weights": weights, "image_size": image_size}
        self.dim, self.patch_grid = _DIMS[model], -(-image_size // 32)
        self._encoder: EfficientNetEncoder | None = None

    def cache_key(self):
        return {"name": "efficientnet", **self.kw}

    def transform(self):
        size = self.kw["image_size"]
        return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(*_IMAGENET)])

    def train_transform(self):
        """Koh et al.'s augmentation (as ``InceptionBackbone``): color jitter, random resized crop, flip."""
        return T.Compose([T.ColorJitter(brightness=KOH_BRIGHTNESS, saturation=KOH_SATURATION),
                          T.RandomResizedCrop(self.kw["image_size"], scale=KOH_SCALE, ratio=KOH_RATIO),
                          T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(*_IMAGENET)])

    def augment_batch(self, images, g):
        """``train_transform`` as tensor operations on a decoded batch (see ``backbones.augment``)."""
        return koh_augment(images, self.kw["image_size"], _IMAGENET[0], _IMAGENET[1], g)

    @property
    def frozen(self) -> EfficientNetEncoder:
        if self._encoder is None:
            import torchvision

            with rng_preserved():  # layers initialize from the global RNG before the weights load over them
                net = getattr(torchvision.models, self.kw["model"])(weights=self.kw["weights"])
            self._encoder = EfficientNetEncoder(net).eval().requires_grad_(False).to(self.device)
        return self._encoder

    def encoder(self, aux: bool = False) -> nn.Module:
        if aux:
            raise ValueError("EfficientNet has no auxiliary tap; remove `stages.training.aux`")
        return copy.deepcopy(self.frozen).requires_grad_(True)

    def to(self, device):
        if self._encoder is not None:
            self._encoder.to(device)
        return super().to(device)

    @torch.no_grad()
    def encode_patches(self, images):
        return self.frozen.patches(images.to(self.device)).float()

    def encode_images(self, images):
        return self.encode_patches(images).mean(1)
