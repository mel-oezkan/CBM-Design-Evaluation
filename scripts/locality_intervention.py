"""Locality intervention (Raman et al., "Do Concept Bottleneck Models Respect Localities?", TMLR,
arXiv 2401.01259, section 4.2) on the stored test concept scores of finished runs.

For concept ``j`` and image ``i``, the paper takes the image ``l`` with the same ground-truth value of
``j`` whose prediction differs most, and averages over concepts::

    h_i = 1/K * sum_j  max_{l : c_lj = c_ij} |g(x_l)_j - g(x_i)_j|

The paper does not say how it averages over images or which pool ``l`` comes from; here both are the
test split of the run, and ``li`` is the mean over (image, concept) pairs. Lower is better: a concept
that reads only its own region gives similar scores to images that agree on that concept.

Additions for the species-shortcut question (not in the paper):

* ``li_mean``: the mean instead of the max over ``l`` (the max is set by the single most extreme
  image, so it grows with the pool size).
* ``li_same_species`` / ``li_other_species``: the max over ``l`` of the same species / of other
  species only. A model that predicts a species lookup gives similar scores within a species and
  different ones across species, whatever the concept label says. The max grows with the pool,
  and the other-species pool is about 20x larger, so compare these two with care.
* ``li_mean_same_species`` / ``li_mean_other_species``: the same split with the mean, which does
  not grow with the pool. Their ratio (same / other) is near 0 for a species lookup.

Each metric is computed against two ground truths: ``vote`` (the class-level majority vote, every
image) and ``photo`` (the image's own annotation, only where the worker saw the part).

Usage (on Modal, through ``modal_ops.py launch``; reads run folders, no model and no features)::

    python scripts/locality_intervention.py --root /tmp/cub/CUB_200_2011 \
        --launch /vol/ops/<launch_id> [--launch ...] --out results/locality_intervention.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cbm_eval.registry import DATASETS, load_all
from cbm_eval.stages.common import match_names


def locality_intervention(
    g: torch.Tensor, c: torch.Tensor, ok: torch.Tensor, y: torch.Tensor
) -> dict[str, float]:
    """Scores ``g`` (N, K) in [0, 1], labels ``c`` (N, K) bool, valid pairs ``ok`` (N, K) bool,
    species ``y`` (N,). Means over the valid (image, concept) pairs that have at least one partner."""
    sums = {
        k: 0.0
        for k in (
            "li",
            "li_mean",
            "li_same_species",
            "li_other_species",
            "li_mean_same_species",
            "li_mean_other_species",
        )
    }
    counts = dict.fromkeys(sums, 0)
    same = y[:, None] == y[None, :]  # (N, N)
    eye = torch.eye(len(y), dtype=torch.bool)
    for j in range(g.shape[1]):
        gj, cj, okj = g[:, j], c[:, j], ok[:, j]
        pool = (
            okj[None, :] & okj[:, None] & (cj[None, :] == cj[:, None]) & ~eye
        )  # (N, N)
        diff = (gj[None, :] - gj[:, None]).abs()
        for name, mask in (
            ("li", pool),
            ("li_same_species", pool & same),
            ("li_other_species", pool & ~same),
        ):
            has = mask.any(1)
            if has.any():
                sums[name] += float(diff.masked_fill(~mask, -1).amax(1)[has].sum())
                counts[name] += int(has.sum())
        for name, mask in (
            ("li_mean", pool),
            ("li_mean_same_species", pool & same),
            ("li_mean_other_species", pool & ~same),
        ):
            has = mask.any(1)
            if has.any():
                mean = (diff * mask).sum(1)[has] / mask.sum(1)[has]
                sums[name] += float(mean.sum())
                counts[name] += int(has.sum())
    return {k: sums[k] / counts[k] if counts[k] else float("nan") for k in sums}


def runs(launch: Path):
    for d in sorted((launch / "runs").glob("*/*")):
        if (d / "concept_scores.pt").exists() and (d / "config.json").exists():
            yield d


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="unpacked CUB_200_2011")
    ap.add_argument("--launch", action="append", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    load_all()
    datasets: dict[str, object] = {}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        ""
    )  # one line per run as it finishes, so a stopped job keeps what it did
    n = 0
    for launch in a.launch:
        for d in runs(launch):
            cfg = json.loads((d / "config.json").read_text())
            spec = {**cfg["dataset"], "root": a.root}
            key = json.dumps(spec, sort_keys=True)
            if key not in datasets:
                datasets[key] = DATASETS.build(spec)
            ds = datasets[key]
            names = json.loads((d / "concepts.json").read_text())["names"]
            idx = match_names(names, ds.concept_names)
            if any(i is None for i in idx):
                raise ValueError(f"{d}: concepts missing from the dataset: {names}")
            g = torch.load(d / "concept_scores.pt")[a.split].float()
            ev = ds.concept_evidence(a.split)
            y = torch.tensor([s.label for s in ds.samples(a.split)])
            if g.shape != (len(y), len(names)):
                raise ValueError(
                    f"{d}: scores {tuple(g.shape)} vs {len(y)} images x {len(names)} concepts"
                )
            row = {
                "launch": launch.name,
                "run": d.name,
                "backbone": cfg["backbone"]["name"],
                "classes": cfg["dataset"].get("classes"),
                "labels": "class"
                if cfg["dataset"].get("class_level_concepts", True)
                else "image",
                "training": cfg["stages"]["training"]["name"],
            }
            truth = {
                "vote": (ev.species[:, idx], torch.ones_like(ev.visible[:, idx])),
                "photo": (ev.photo[:, idx], ev.visible[:, idx]),
            }
            for t, (c, ok) in truth.items():
                for k, v in locality_intervention(g, c, ok, y).items():
                    row[f"{t}.{k}"] = v
            with a.out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            n += 1
            print(
                d.name,
                row["labels"],
                row["training"],
                {k: round(v, 3) for k, v in row.items() if "." in k},
                flush=True,
            )
    print(f"{n} runs -> {a.out}")


if __name__ == "__main__":
    main()
