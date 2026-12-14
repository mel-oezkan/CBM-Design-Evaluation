"""The cross-attention concept layer: each concept attends over an image's patch bag. Offline, on the
synthetic dataset and the ``toy`` backbone (whose text encoder lives in the patch space)."""

import math

import pytest
import torch

from cbm_eval.pipeline import PipelineBuilder, run
from cbm_eval.stages.base import AlignedConcepts
from cbm_eval.stages.generation import CrossAttention, CrossAttentionLayer
from cbm_eval.structures import Bag, ConceptSet

XATTN = {
    "instances": {"name": "patches"},
    "stages.generation": {"name": "cross_attention"},
    "stages.alignment": {"name": "human"},
    "stages.predictor": {"name": "dense"},
}


def _ok(metrics):
    return all(not math.isnan(v) for v in metrics.values())


@pytest.mark.parametrize("training", ["sequential", "joint"])
def test_text_queries_end_to_end(base_cfg, training):
    cfg = base_cfg.with_overrides(XATTN).with_overrides(
        {"stages.training": {"name": training, "epochs": 30}}
    )
    m = run(cfg, save=False).metrics
    assert _ok(m), m
    assert m["instances.per_image"] == 16
    assert m["shift.test.acc"] > 0.5
    # the attention is the map; on the toy data the text queries find the concept's patch
    assert m["localization.pointing_game"] > 2 * m["localization.pointing_chance"]


@pytest.mark.parametrize(
    "override",
    [
        {"stages.generation": {"name": "cross_attention", "queries": "learned"}},
        {
            "stages.generation": {
                "name": "cross_attention",
                "train_queries": False,
                "key_proj": False,
            }
        },
        {"stages.alignment": {"name": "clip"}},
        {"stages.alignment": {"name": "weights"}},  # frozen, target-free: calibrated
        {"stages.training": {"name": "independent", "epochs": 5}},
        {"stages.predictor": {"name": "sparse", "lam": 1e-3}},
        # image-level logits, so concept accuracy is defined (unlike per-instance bags)
        {
            "stages.training": {
                "name": "sequential",
                "epochs": 5,
                "concept_select": "val_acc",
            }
        },
    ],
)
def test_variants_run(base_cfg, override):
    cfg = (
        base_cfg.with_overrides(XATTN)
        .with_overrides({"stages.training": {"name": "sequential", "epochs": 5}})
        .with_overrides(override)
    )
    assert _ok(run(cfg, save=False).metrics)


def test_save_and_load_give_the_same_predictions(base_cfg):
    cfg = base_cfg.with_overrides(XATTN).with_overrides(
        {
            "stages.training": {"name": "joint", "epochs": 3},
            "evaluation": [{"name": "shift"}],
        }
    )
    res = run(cfg, save=True)
    builder = PipelineBuilder(cfg)
    ctx = builder.context()
    loaded = builder.load(ctx, res.run_dir)
    x, bag = ctx.inputs("test")
    a, b = res.cbm.predict(x, bag=bag), loaded.predict(x, bag=bag)
    assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])
    assert a[1].shape == (len(x), len(loaded.concepts))  # image-level concepts


@pytest.mark.parametrize(
    "override,match",
    [
        ({"instances": None}, "set `instances"),
        ({"stages.predictor": {"name": "mil"}}, "image-level predictor"),
        # refused before any data or alignment work
        ({"stages.predictor": {"name": "residual"}}, "concept-only predictor"),
    ],
)
def test_builder_refuses(base_cfg, override, match):
    with pytest.raises(ValueError, match=match):
        PipelineBuilder(base_cfg.with_overrides(XATTN).with_overrides(override))


@pytest.mark.parametrize(
    "override,match",
    [
        ({"stages.alignment": {"name": "segment_clip"}}, "image-level alignment"),
    ],
)
def test_training_refuses(base_cfg, override, match):
    cfg = base_cfg.with_overrides(XATTN).with_overrides(override)
    with pytest.raises(ValueError, match=match):
        run(cfg, save=False)


def test_text_queries_need_a_text_encoder(base_cfg):
    builder = PipelineBuilder(base_cfg.with_overrides(XATTN))
    ctx = builder.context()
    concepts = builder.concepts(ctx)
    ctx.backbone.has_text = False
    with pytest.raises(ValueError, match="queries: learned"):
        builder.train(ctx, concepts)


def test_other_generations_still_refuse_bags_with_a_dense_head(base_cfg):
    cfg = base_cfg.with_overrides(XATTN).with_overrides(
        {"stages.generation": {"name": "scores"}}
    )
    with pytest.raises(ValueError, match="bag-aware predictor"):
        PipelineBuilder(cfg)


# -- unit tests ------------------------------------------------------------------------------------


def _layer(k=3, d=5, **kw):
    torch.manual_seed(0)
    aligned = AlignedConcepts(
        ConceptSet([f"c{i}" for i in range(k)]), target_type="binary"
    )
    return CrossAttentionLayer(d, aligned, torch.randn(k, d), **kw)


def test_logits_are_attention_weighted_patch_scores():
    layer = _layer(temperature=0.5)
    x = torch.randn(4, 7, 5)
    alpha = layer.attention(x)  # (N, M, K)
    assert alpha.shape == (4, 7, 3)
    assert torch.allclose(alpha.sum(1), torch.ones(4, 3))
    per_patch = layer.linear(layer.normalize(x))  # (N, M, K)
    assert torch.allclose(
        layer.concept_logits(x), (alpha * per_patch).sum(1), atol=1e-6
    )


def test_identity_keys_start_at_the_centered_patch_query_cosine():
    layer = _layer(temperature=1.0)
    x = torch.randn(2, 6, 5) * 3 + 2  # a shared offset, as CLIP patch tokens have
    layer.fit_input_stats(x)
    cos = torch.nn.functional.cosine_similarity(
        (x - layer.x_mean)[:, :, None], layer.queries[None, None], dim=-1
    )
    assert torch.allclose(layer.attention(x), cos.softmax(1), atol=1e-5)


def test_calibration_ignores_dropout():
    x = torch.randn(8, 6, 5)
    plain, dropped = _layer(), _layer(dropout=0.5)
    plain.target_type = dropped.target_type = None
    dropped.train()
    state = torch.random.get_rng_state()
    plain.calibrate(x), dropped.calibrate(x)
    assert torch.equal(torch.random.get_rng_state(), state)  # no dropout draws
    assert torch.allclose(plain.c_mean, dropped.c_mean)
    assert torch.allclose(plain.c_std, dropped.c_std)


def test_refuses_padded_bags():
    layer = _layer()
    with pytest.raises(ValueError, match="unpadded"):
        layer.concept_logits(torch.randn(6, 5))  # the rows of a padded bag
    mask = torch.ones(2, 4, dtype=torch.bool)
    mask[0, 3] = False
    layer.target_type = None
    with pytest.raises(ValueError, match="padded"):
        layer.calibrate(torch.randn(2, 4, 5), Bag(mask))


def test_frozen_alignment_freezes_queries_and_keys():
    aligned = AlignedConcepts(
        ConceptSet(["a", "b"]),
        target_type=None,
        init_weight=torch.randn(2, 5),
        frozen=True,
    )
    layer = CrossAttention().build(5, aligned, text=torch.randn(2, 5))
    assert layer.concept_params() == []


def test_query_shape_is_checked():
    with pytest.raises(ValueError, match="expected"):
        _layer().__class__(
            5,
            AlignedConcepts(ConceptSet(["a"]), target_type="binary"),
            torch.randn(1, 4),
        )


def test_unknown_queries_kind():
    with pytest.raises(ValueError, match="text or learned"):
        CrossAttention(queries="random")
