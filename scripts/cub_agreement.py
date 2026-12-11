"""Rank CUB classes and concepts by how often the photo agrees with the class-level label.

Agreement is measured on training images, on (image, concept) pairs whose part the worker saw
(``CUB.concept_evidence``): ``pos`` is the share of class-"present" pairs the photo confirms,
``neg`` the share of class-"absent" pairs it confirms, and ``bal`` their mean.

The script picks the inputs of configs/ablations/cub_agreement.yaml and prints them as YAML:

1. Classes ranked by ``bal`` over all class-level concepts. The start set is the top ``--start``
   classes; each growth step adds the next ``--step`` lowest-agreement classes (bottom block first).
2. ``--k`` concepts, greedily: each step takes the concept that separates the most still-identical
   pairs of start classes, then of the largest set, then has the higher ``bal``. Only concepts with
   ``bal`` at least the median qualify, at most one per attribute group (``has_bill_shape``,
   ``has_wing_color``, ...) and ``--per-value`` per value (``yellow``, ``black``, ...).
   Concepts come from the class-level vocabulary of ``majority_vote: koh`` (112).

Usage (reads only the local CUB folders; no model, no features):
    python scripts/cub_agreement.py --root data/CUB_200_2011 \
        --split-dir data/CUB_processed/class_attr_data_10
"""

from __future__ import annotations

import argparse

import numpy as np

from cbm_eval.data.cub import CUB


def agreement(ev, mask_rows=None, cols=None):
    """(pos, neg, bal) over visible pairs of the selected rows and columns."""
    photo, vis, species = ev.photo.numpy(), ev.visible.numpy(), ev.species.numpy()
    if mask_rows is not None:
        photo, vis, species = photo[mask_rows], vis[mask_rows], species[mask_rows]
    if cols is not None:
        photo, vis, species = photo[:, cols], vis[:, cols], species[:, cols]
    pos = (species & vis & photo).sum() / max((species & vis).sum(), 1)
    neg = (~species & vis & ~photo).sum() / max((~species & vis).sum(), 1)
    return pos, neg, (pos + neg) / 2


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default="data/CUB_200_2011")
    ap.add_argument("--split-dir", default="data/CUB_processed/class_attr_data_10")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--per-value", type=int, default=2)
    ap.add_argument("--start", type=int, default=20)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args()

    ds = CUB(a.root, majority_vote="koh", split_dir=a.split_dir)
    ev, names = ds.concept_evidence("train"), ds.concept_names
    labels = np.array([s.label for s in ds.samples("train")])
    cls_vec = ds.class_concepts().bool().numpy()  # (200, 112)
    parts = [tuple(g) or ("whole bird",) for g in ds._concept_groups]

    per = np.array([agreement(ev, labels == c) for c in range(len(ds.class_names))])
    order = list(np.argsort(-per[:, 2], kind="stable"))
    blocks = [order[: a.start]]
    low = order[::-1]
    for s in range(a.steps):
        blocks.append(low[s * a.step : (s + 1) * a.step])
    start, final = blocks[0], [c for b in blocks for c in b]

    per_k = np.array([agreement(ev, cols=[k]) for k in range(len(names))])
    group = [n.split("::")[0] for n in names]
    value = [n.split("::")[1] for n in names]
    floor = np.median(per_k[:, 2])

    def unsplit(classes, chosen):
        """(P, 112) bool: for each pair of classes not yet told apart by ``chosen``, which concepts differ."""
        v = cls_vec[classes]
        i, j = np.triu_indices(len(classes), 1)
        diff = v[i] != v[j]
        return diff[~diff[:, chosen].any(1)] if chosen else diff

    chosen: list[int] = []
    for _ in range(a.k):
        g_start, g_final = unsplit(start, chosen).sum(0), unsplit(final, chosen).sum(0)
        best, best_key = None, None
        for k in range(len(names)):
            if (
                k in chosen
                or per_k[k, 2] < floor
                or group[k] in {group[c] for c in chosen}
                or sum(value[c] == value[k] for c in chosen) >= a.per_value
            ):
                continue
            key = (g_start[k], g_final[k], per_k[k, 2])
            if best_key is None or key > best_key:
                best, best_key = k, key
        if best is None:
            break
        chosen.append(best)
    chosen.sort()

    print(f"# {len(chosen)} concepts (pos, neg, bal over all training images):")
    for k in chosen:
        print(
            f"#   {names[k]:42s} {per_k[k, 0]:.3f} {per_k[k, 1]:.3f} {per_k[k, 2]:.3f}  {'/'.join(parts[k])}"
        )
    print("names: [" + ", ".join(names[k] for k in chosen) + "]")

    print(
        "\n# class sets (CUB ids), mean class pos and bal (all concepts), distinct class vectors on the chosen ones:"
    )
    members: list[int] = []
    for s, block in enumerate(blocks):
        members = members + list(block)
        vecs = {tuple(cls_vec[c, chosen]) for c in members}
        bal = per[members, 2].mean()
        pos = per[members, 0].mean()
        ids = sorted(int(c) + 1 for c in members)
        print(
            f"# grow-{s}: {len(members)} classes, mean pos {pos:.3f}, bal {bal:.3f}, {len(vecs)} distinct vectors"
        )
        print(f"grow_{s}: {ids}")
    print("\n# start classes and the blocks added, with bal:")
    for s, block in enumerate(blocks):
        print(
            f"#  block {s}: "
            + ", ".join(f"{ds.class_names[c]} {per[c, 2]:.2f}" for c in block)
        )


if __name__ == "__main__":
    main()
