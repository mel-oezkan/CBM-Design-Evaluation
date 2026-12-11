"""CUB class subsets, per-image concept evidence, the `keep` filter and the `evidence` evaluator."""

from __future__ import annotations

import math

import pytest
import torch

from cbm_eval.config import ExperimentConfig
from cbm_eval.data.cub import CUB
from cbm_eval.pipeline import run


def _hide_first_attribute(root, every: int = 3):
    """Mark attribute 1 "not visible" (certainty 1, present 0) on every ``every``-th image."""
    path = root / "attributes" / "image_attribute_labels.txt"
    rows = []
    for line in path.read_text().splitlines():
        img, attr, *rest = line.split()
        if attr == "1" and int(img) % every == 0:
            rest = ["0", "1", *rest[2:]]
        rows.append(" ".join([img, attr, *rest]))
    path.write_text("\n".join(rows))


def test_class_subset_keeps_the_full_vote_and_relabels(cub_root):
    full = CUB(str(cub_root), min_class_count=1, val_fraction=0.0)
    sub = CUB(str(cub_root), min_class_count=1, val_fraction=0.0, classes=[2])
    assert sub.class_names == ["B bird"] and sub.concept_names == full.concept_names
    assert torch.equal(sub.class_concepts(), full.class_concepts()[1:2])
    for split in ("train", "test"):
        kept = [s for s in full.samples(split) if s.label == 1]
        got = sub.samples(split)
        assert [s.image for s in got] == [s.image for s in kept]
        assert {s.label for s in got} == {0}
        assert [s.concepts for s in got] == [s.concepts for s in kept]
    assert sub.cache_key()["classes"] == [2] and "classes" not in full.cache_key()


@pytest.mark.parametrize("classes", [[], [1, 1], [0], [3]])
def test_bad_class_subsets_are_refused(cub_root, classes):
    with pytest.raises(ValueError, match="dataset.classes"):
        CUB(str(cub_root), classes=classes)


@pytest.mark.parametrize("class_level", [True, False])
def test_concept_evidence_lines_up_with_samples(cub_root, class_level):
    _hide_first_attribute(cub_root)
    ds = CUB(
        str(cub_root),
        min_class_count=1,
        val_fraction=0.3,
        class_level_concepts=class_level,
        majority_vote="koh",
    )
    for split in ("train", "val", "test"):
        samples, ev = ds.samples(split), ds.concept_evidence(split)
        n, k = len(samples), len(ds.concept_names)
        assert ev.photo.shape == ev.visible.shape == ev.species.shape == (n, k)
        labels = torch.tensor([s.concepts for s in samples]).bool()
        assert torch.equal(labels, ev.species if class_level else ev.photo)
        hidden = [int(s.image.rsplit("_", 1)[1][:4]) % 3 == 0 for s in samples]
        assert ev.visible[:, 0].tolist() == [not h for h in hidden]
        assert ev.visible[:, 1:].all() and not (ev.photo & ~ev.visible).any()
        # species labels are one row per class
        for c in (0, 1):
            rows = ev.species[[s.label == c for s in samples]]
            assert (rows == rows[:1]).all()


def _cfg(cub_root, tmp_path, **dataset):
    return ExperimentConfig.from_dict(
        {
            "dataset": {
                "name": "cub",
                "root": str(cub_root),
                "min_class_count": 1,
                "val_fraction": 0.3,
                "classes": [1, 2],
                **dataset,
            },
            "backbone": {
                "name": "resnet",
                "model": "resnet18",
                "weights": None,
                "image_size": 64,
            },
            "stages": {
                "discovery": {"name": "dataset"},
                "filtering": [
                    {
                        "name": "keep",
                        "names": ["has_size::small", "has_bill_shape::dagger"],
                    }
                ],
                "generation": {"name": "scores"},
                "alignment": {"name": "human"},
                "predictor": {"name": "dense"},
                "training": {"name": "sequential", "epochs": 2},
            },
            "evaluation": [{"name": "concepts"}, {"name": "evidence"}],
            "device": "cpu",
            "paths": {
                "cache": str(tmp_path / "cache"),
                "runs": str(tmp_path / "runs"),
                "results": str(tmp_path / "r.jsonl"),
            },
        }
    )


@pytest.mark.parametrize("class_level", [True, False])
def test_evidence_evaluator_runs_on_a_class_subset(cub_root, tmp_path, class_level):
    _hide_first_attribute(cub_root)
    res = run(_cfg(cub_root, tmp_path, class_level_concepts=class_level), save=False)
    m = res.metrics
    assert m["n_concepts"] == 2
    for key in ("photo_error", "species_error", "conflict_rate"):
        assert 0 <= m[f"evidence.test.{key}"] <= 1
    f = m["evidence.test.follow_photo"]
    assert math.isnan(f) or 0 <= f <= 1


def test_evidence_evaluator_reports_nothing_without_evidence(tmp_path):
    cfg = ExperimentConfig.from_dict(
        {
            "dataset": {"name": "synthetic"},
            "backbone": {"name": "toy"},
            "stages": {
                "discovery": {"name": "dataset"},
                "filtering": [],
                "generation": {"name": "scores"},
                "alignment": {"name": "human"},
                "predictor": {"name": "dense"},
                "training": {"name": "sequential", "epochs": 1},
            },
            "evaluation": [{"name": "evidence"}],
            "paths": {
                "cache": str(tmp_path / "c"),
                "results": str(tmp_path / "r.jsonl"),
            },
        }
    )
    assert not any(k.startswith("evidence.") for k in run(cfg, save=False).metrics)


def test_keep_filter_refuses_unknown_names(cub_root, tmp_path):
    cfg = _cfg(cub_root, tmp_path).with_overrides(
        {"stages.filtering": [{"name": "keep", "names": ["has_bill_shape::nope"]}]}
    )
    with pytest.raises(ValueError, match="has_bill_shape::nope"):
        run(cfg, save=False)
