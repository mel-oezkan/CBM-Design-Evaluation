"""The VGG backbone (random init, so nothing is downloaded) and the ``cub_vgg_sequential`` anchor
end to end on a tiny fake CUB, with fine-tuning."""

import pytest
import torch

from cbm_eval.backbones.vgg import VGGBackbone
from cbm_eval.config import load_config
from cbm_eval.pipeline import run
from cbm_eval.utils import rng_state, seed_everything


@pytest.fixture(scope="module")
def vgg():
    return VGGBackbone(model="vgg11", weights=None, image_size=32)


def test_fine_tunable_encoder_matches_frozen_fc7_features(vgg):
    x = torch.randn(2, 3, 32, 32)
    feats = vgg.encode_images(x)
    assert (
        feats.shape == (2, vgg.dim) == (2, 4096) and (feats >= 0).all()
    )  # after fc7's ReLU
    enc = vgg.encoder()
    assert all(p.requires_grad for p in enc.parameters())
    assert not any(p.requires_grad for p in vgg.frozen.parameters())
    with torch.no_grad():
        assert torch.allclose(enc.eval()(x), feats, atol=1e-5)
    assert vgg.patch_grid is None and vgg.aux_dim is None
    with pytest.raises(ValueError, match="aux"):
        vgg.encoder(aux=True)


def test_decoded_batches_fit_the_encoder(vgg):
    images = [torch.randint(0, 255, (3, 40, 60), dtype=torch.uint8) for _ in range(2)]
    x = vgg.augment_batch(images, torch.Generator().manual_seed(0))
    assert x.shape == (2, 3, 32, 32)
    assert vgg.train_transform().transforms[-1] is vgg.norm


def test_building_vgg_draws_nothing():
    seed_everything(0)
    before = rng_state()
    VGGBackbone(model="vgg11", weights=None).encoder()
    assert rng_state() == before


def test_cub_vgg_sequential_anchor_fine_tunes_on_fake_cub(cub_root, tmp_path):
    cfg = load_config("configs/anchors/cub_vgg_sequential.yaml")
    training = cfg.stages["training"] | {
        "epochs": 2,
        "finetune": cfg.stages["training"]["finetune"]
        | {"epochs": 1, "batch_size": 4, "num_workers": 0},
        "device": "cpu",
    }
    cfg = cfg.with_overrides(
        {
            "dataset": {
                "name": "cub",
                "root": str(cub_root),
                "majority_vote": "koh",
                "min_class_count": 1,
                "val_fraction": 0.3,
            },
            # random init: no download; vgg11 at 32 px keeps the test fast
            "backbone": {
                "name": "vgg",
                "model": "vgg11",
                "weights": None,
                "image_size": 32,
            },
            "stages.training": training,
            "device": "cpu",
            "paths": {
                "cache": str(tmp_path / "cache"),
                "runs": str(tmp_path / "runs"),
                "results": str(tmp_path / "r.jsonl"),
            },
        }
    )
    m = run(cfg, save=False).metrics
    assert 0 <= m["shift.test.acc"] <= 1
    assert 0 <= m["concepts.test.concept_error"] <= 1
