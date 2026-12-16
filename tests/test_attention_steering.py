"""``training: sequential_steered``: the cross-attention is pulled to the annotated parts. Offline, on the
synthetic dataset (with part annotations added here) and on the tiny fake CUB folder."""

import dataclasses
import math

import pytest
import torch

from cbm_eval.config import ExperimentConfig
from cbm_eval.data.base import PartAnnotation, PartSpec
from cbm_eval.data.parts import point_regions
from cbm_eval.data.synthetic import SyntheticDataset
from cbm_eval.pipeline import PipelineBuilder, run
from cbm_eval.registry import DATASETS
from cbm_eval.stages.base import AlignedConcepts
from cbm_eval.stages.generation import CrossAttentionLayer
from cbm_eval.stages.training import Batch, SequentialSteered
from cbm_eval.structures import ConceptSet


@DATASETS.register("test_synthetic_parts")
class SyntheticParts(SyntheticDataset):
    """Synthetic data whose concepts each have their own part: the patch that holds the prototype."""

    name = "test_synthetic_parts"

    def part_spec(self):
        k = len(self.concept_names)
        return PartSpec(
            keypoint_groups=list(self.concept_names),
            seg_groups=[],
            concept_keypoints=torch.eye(k, dtype=torch.bool),
            concept_segs=torch.zeros(k, 0, dtype=torch.bool),
        )

    def _generate(self, split):
        size = (self.grid, self.grid)
        return [
            dataclasses.replace(
                s,
                parts=PartAnnotation(
                    size=size,
                    points={
                        self.concept_names[k]: [(x, y)]
                        for k, (x, y, _, _) in s.keypoints.items()
                    },
                ),
            )
            for s in super()._generate(split)
        ]


STEERED = {"name": "sequential_steered", "epochs": 30, "attention_radius": 0}


@pytest.fixture
def cfg(base_cfg):
    """Learned queries: unsteered, they find the concept's patch far less often than text queries."""
    return base_cfg.with_overrides(
        {
            "dataset": {
                "name": "test_synthetic_parts",
                "sizes": {"train": 400, "val": 200, "test": 300},
            },
            "instances": {"name": "patches"},
            "stages.generation": {"name": "cross_attention", "queries": "learned"},
            "stages.alignment": {"name": "human"},
            "stages.predictor": {"name": "dense"},
            "stages.training": {"name": "sequential", "epochs": 30},
        }
    )


def test_steering_moves_the_attention_to_the_part(cfg):
    plain = run(cfg, save=False)
    steered = run(cfg.with_overrides({"stages.training": STEERED}), save=False)
    a, b = plain.metrics, steered.metrics
    assert b["localization.pointing_game"] > a["localization.pointing_game"] + 0.1
    assert b["localization.pointing_game"] > 2 * b["localization.pointing_chance"]
    assert all(not math.isnan(v) for v in b.values())
    uniform = math.log(16)  # -log of the mass on one of 16 patches
    assert steered.cbm.train_log["concept_attention_val_loss"] < uniform
    assert "concept_attention_val_loss" not in plain.cbm.train_log


@pytest.mark.parametrize("option", [{"attention_gate": "present"}, {"dropout": 0.2}])
def test_variants_run(cfg, option):
    if "dropout" in option:
        o = {"stages.generation": {"name": "cross_attention", **option}}
        o["stages.training"] = STEERED | {"epochs": 2}
    else:
        o = {"stages.training": STEERED | {"epochs": 2} | option}
    m = run(cfg.with_overrides(o), save=False).metrics
    assert all(not math.isnan(v) for v in m.values())


def test_cub_parts_are_mapped_through_the_crop(tmp_path, cub_root):
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {
                "name": "cub",
                "root": str(cub_root),
                "val_fraction": 0.3,
                "class_level_concepts": False,
            },
            "backbone": {
                "name": "resnet",
                "model": "resnet18",
                "weights": None,
                "image_size": 64,
            },
            "instances": {"name": "patches"},
            "stages": {
                "discovery": {"name": "dataset"},
                "filtering": [{"name": "rules", "remove_class_names": False}],
                "generation": {"name": "cross_attention", "queries": "learned"},
                "alignment": {"name": "human"},
                "predictor": {"name": "dense"},
                "training": {"name": "sequential_steered", "epochs": 2},
            },
            "evaluation": [{"name": "keypoint_distance"}],
            "device": "cpu",
            "paths": {"cache": str(tmp_path / "c"), "runs": str(tmp_path / "r")},
        }
    )
    builder = PipelineBuilder(cfg)
    ctx = builder.context()
    aligned = builder.alignment.fit(builder.concepts(ctx), ctx)
    b = builder.training._batch(ctx, aligned, "train")
    grid, parts = math.isqrt(b.x.shape[1]), ctx.parts("train")
    assert b.roi.shape == (len(b), len(aligned.concepts), grid * grid)
    k = aligned.concepts.names.index("has_wing_color::blue")
    wing = parts.points[:, parts.keypoint_groups.index("wing")]
    assert torch.equal(b.roi[:, k], point_regions(wing[:, None], grid)[:, 0])
    # a concept about the whole bird has no part, so it is never steered
    assert not b.roi[:, aligned.concepts.names.index("has_size::small")].any()
    # `present` keeps only the pairs whose concept target is 1 (on the synthetic data both gates agree)
    builder.training.attention_gate = "present"
    present = builder.training._batch(ctx, aligned, "train").roi
    assert torch.equal(present, b.roi & (b.t > 0.5)[..., None])
    assert present.any() and not torch.equal(present, b.roi)
    assert "keypoint_distance.dist" in run(cfg, save=False).metrics


# -- unit tests ------------------------------------------------------------------------------------


def test_point_regions():
    nan = math.nan
    # (N=1, Q=4, R=2, xy): two points, a corner, the far edge (1.0), hidden
    pts = torch.tensor(
        [
            [
                [[0.1, 0.1], [0.9, 0.6]],
                [[0.0, 0.0], [nan, nan]],
                [[1.0, 1.0], [nan, nan]],
                [[nan, nan], [nan, nan]],
            ]
        ]
    )
    cells = lambda r: [
        sorted(r[0, q].nonzero().flatten().tolist()) for q in range(pts.shape[1])
    ]
    # row-major 4 x 4: (x 0.9, y 0.6) is row 2, column 3
    assert cells(point_regions(pts, 4, radius=0)) == [[0, 11], [0], [15], []]
    assert cells(point_regions(pts, 4, radius=1))[1:] == [
        [0, 1, 4, 5],
        [10, 11, 14, 15],
        [],
    ]


def _layer(k=2, d=5, **kw):
    torch.manual_seed(0)
    aligned = AlignedConcepts(
        ConceptSet([f"c{i}" for i in range(k)]), target_type="binary"
    )
    return CrossAttentionLayer(d, aligned, torch.randn(k, d), **kw)


def test_loss_is_the_log_attention_mass_of_steered_pairs():
    layer, x = _layer(temperature=0.5), torch.randn(3, 4, 5)
    roi = torch.zeros(3, 2, 4, dtype=torch.bool)
    roi[0, 0, [1, 2]] = True
    roi[2, 1, 3] = True
    b = Batch(x, torch.zeros(3, dtype=torch.long), torch.zeros(3, 2), roi=roi)
    alpha = layer.attention(x)
    want = -(alpha[0, [1, 2], 0].sum().log() + alpha[2, 3, 1].log()) / 2
    stage = SequentialSteered(attention_weight=0.5)
    assert torch.allclose(stage._attention_loss(layer, b), want, atol=1e-6)
    plain = super(SequentialSteered, stage)._concept_loss(layer, b)
    assert torch.allclose(stage._concept_loss(layer, b), plain + 0.5 * want, atol=1e-6)
    off = dataclasses.replace(b, roi=torch.zeros_like(roi))
    assert torch.equal(stage._concept_loss(layer, off), plain)


def test_gradient_is_useful_when_no_attention_is_on_the_part():
    """At a sharp temperature the softmax underflows to 0 off its peak; the loss must not."""
    layer, x = _layer(temperature=1e-3), torch.randn(1, 6, 5)
    worst = layer.attention(x)[0, :, 0].argmin()
    assert layer.attention(x)[0, worst, 0] == 0
    roi = torch.zeros(1, 2, 6, dtype=torch.bool)
    roi[0, 0, worst] = True
    b = Batch(x, torch.zeros(1, dtype=torch.long), torch.zeros(1, 2), roi=roi)
    loss = SequentialSteered()._attention_loss(layer, b)
    loss.backward()
    assert torch.isfinite(loss) and loss > 10
    assert torch.isfinite(layer.queries.grad).all() and layer.queries.grad[0].any()


@pytest.mark.parametrize(
    "override,match",
    [
        ({"stages.generation": {"name": "scores"}}, "cross_attention"),
        ({"stages.training": STEERED | {"attention_weight": 0}}, "must be positive"),
        ({"stages.training": STEERED | {"attention_radius": -1}}, "0 "),
        (
            {"stages.training": STEERED | {"attention_gate": "all"}},
            "visible or present",
        ),
    ],
)
def test_builder_refuses(cfg, override, match):
    cfg = cfg.with_overrides({"stages.training": STEERED}).with_overrides(override)
    if "stages.generation" in override:
        cfg = cfg.with_overrides(
            {"instances": None, "stages.predictor": {"name": "dense"}}
        )
    with pytest.raises(ValueError, match=match):
        PipelineBuilder(cfg)


@pytest.mark.parametrize(
    "override,match",
    [
        ({"dataset": {"name": "synthetic"}}, "part keypoints"),
        ({"stages.alignment": {"name": "weights"}}, "concept targets"),
        (
            {
                "stages.alignment": {"name": "clip"},
                "stages.training": STEERED | {"attention_gate": "present"},
            },
            "binary concept targets",
        ),
    ],
)
def test_training_refuses(cfg, override, match):
    cfg = cfg.with_overrides({"stages.training": STEERED}).with_overrides(override)
    with pytest.raises(ValueError, match=match):
        run(cfg, save=False)
