"""Attention maps of a finished ``generation: cross_attention`` run, and a test of one hypothesis: the
concept queries attend to the few high-norm background tokens of a CLIP ViT (Darcet et al., "Vision
Transformers Need Registers", ICLR 2024) instead of to the bird's parts.

The run's concept layer is rebuilt from ``config.json`` and ``model.pt``. Its attention
(``CrossAttentionLayer.attention``) on the patch tokens of test images is the map that the
``localization`` evaluator scores. As a check, the layer's image-level scores must reproduce the run's
stored test ``concept_scores.pt`` (``check_max_abs_diff``).

Statistics over ``--n`` test images (every (image, concept) pair; "high-norm" = the ``--top`` patch
tokens with the largest L2 norm in that image):

* ``mass_high_norm``: attention mass on the high-norm tokens, against their share ``top / P``;
* ``peak_high_norm``: share of attention peaks on a high-norm token;
* ``peak_shared``: share of concepts whose peak is the image's most common peak (1 = every concept
  looks at the same patch);
* ``peak_border``: share of peaks in the outer ring of the grid, against the ring's share;
* ``entropy``: attention entropy / log(P) (1 = uniform).

Figures (one per image): rows are concepts; columns are the attention, the per-patch concept score
(the readout ``w_k . x_p + b_k``, before the attention weights it) and the token-norm map. Orange box:
the evaluator's 3 x 3 region (``keypoint_mask``, issue #120); cyan dot: the part keypoint through the
real resize / crop; white square: the map's peak.

Usage (on Modal, through ``modal_ops.py launch``)::

    python scripts/xattn_attention_maps.py --root /tmp/cub/CUB_200_2011 \\
        --run /vol/ops/<launch>/runs/cub/<run>-s0 --out results/xattn_maps
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from cbm_eval.data.base import keypoint_mask
from cbm_eval.data.parts import input_geometry, map_points
from cbm_eval.registry import BACKBONES, DATASETS, GENERATION, load_all
from cbm_eval.stages.base import AlignedConcepts
from cbm_eval.stages.common import match_names
from cbm_eval.structures import ConceptSet

IMAGES = [
    "004.Groove_billed_Ani/Groove_Billed_Ani_0037_1560.jpg",
    "057.Rose_breasted_Grosbeak/Rose_Breasted_Grosbeak_0117_39601.jpg",
    "012.Yellow_headed_Blackbird/Yellow_Headed_Blackbird_0108_7937.jpg",
    "101.White_Pelican/White_Pelican_0077_97025.jpg",
    "188.Pileated_Woodpecker/Pileated_Woodpecker_0075_180480.jpg",
]
# First concept of the run that starts with each prefix is drawn.
PREFIXES = ["has_bill_", "has_wing_color", "has_throat_color", "has_breast_color"]
GROUP = {"bill": "beak", "throat": "throat", "wing": "wing", "breast": "breast"}
_VIRIDIS = np.array(
    [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]],
    dtype=np.float32,
)
PANEL = 224


def colormap(a: np.ndarray) -> np.ndarray:
    """(H, W) in [0, 1] -> (H, W, 3) uint8."""
    x = np.clip(a, 0, 1) * (len(_VIRIDIS) - 1)
    i = np.minimum(x.astype(int), len(_VIRIDIS) - 2)
    t = (x - i)[..., None]
    return (_VIRIDIS[i] * (1 - t) + _VIRIDIS[i + 1] * t).astype(np.uint8)


def overlay(img: Image.Image, amap: np.ndarray, grid: int, box, dots, peak):
    a = (amap - amap.min()) / max(float(amap.max() - amap.min()), 1e-8)
    heat = Image.fromarray(colormap(a)).resize((PANEL, PANEL), Image.BILINEAR)
    out = Image.blend(img.convert("RGB"), heat, 0.55)
    d, c = ImageDraw.Draw(out), PANEL / grid
    if box is not None:
        (r0, c0), (r1, c1) = box
        d.rectangle(
            [c0 * c, r0 * c, (c1 + 1) * c - 1, (r1 + 1) * c - 1],
            outline=(255, 170, 0),
            width=3,
        )
    pr, pc = peak
    d.rectangle(
        [pc * c, pr * c, (pc + 1) * c - 1, (pr + 1) * c - 1],
        outline=(255, 255, 255),
        width=2,
    )
    for x, y in dots:
        d.ellipse(
            [x - 5, y - 5, x + 5, y + 5], fill=(0, 220, 255), outline=(0, 0, 0), width=2
        )
    return out


def view_of(bb, pil: Image.Image) -> Image.Image:
    """The image as the patches see it (the transform's resize / crop only), PANEL x PANEL."""
    view = pil
    for t in getattr(bb.transform(), "transforms", []):
        if any(n in type(t).__name__.lower() for n in ("resize", "crop")):
            view = t(view)
    return view.resize((PANEL, PANEL))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="unpacked CUB_200_2011")
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n", type=int, default=300, help="test images for the statistics")
    ap.add_argument("--top", type=int, default=4, help="high-norm tokens per image")
    ap.add_argument(
        "--image", action="append", help="path under images/ (default: 5 test images)"
    )
    a = ap.parse_args()
    load_all()
    torch.set_grad_enabled(False)
    a.out.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((a.run / "config.json").read_text())
    names = json.loads((a.run / "concepts.json").read_text())["names"]
    sd = torch.load(a.run / "model.pt", map_location="cpu")
    stored = torch.load(a.run / "concept_scores.pt", map_location="cpu")["test"].float()
    bb = BACKBONES.build(cfg["backbone"])
    ds = DATASETS.build({**cfg["dataset"], "root": a.root})
    gen = GENERATION.build(cfg["stages"]["generation"])
    if not gen.pools_instances:
        raise ValueError(f"{a.run} is not a cross_attention run")
    layer_sd = {
        k.removeprefix("layer."): v for k, v in sd.items() if k.startswith("layer.")
    }
    k_all, dim = layer_sd["queries"].shape
    aligned = AlignedConcepts(ConceptSet(names), target_type="binary")
    layer = gen.build(dim, aligned, text=torch.zeros(k_all, dim))
    layer.load_state_dict(layer_sd)
    layer.eval()

    test, grid = ds.samples("test"), bb.patch_grid
    p = grid * grid
    ring = torch.zeros(grid, grid, dtype=torch.bool)
    ring[0], ring[-1], ring[:, 0], ring[:, -1] = True, True, True, True
    ring = ring.flatten()
    k_ds = match_names(names, ds.concept_names)
    tf = bb.transform()

    def encode(idx):
        s = test[idx]
        pil = Image.open(s.image).convert("RGB")
        z = bb.encode_patches(tf(pil)[None]).float().cpu()  # (1, P, D)
        return s, pil, z

    # -- statistics over --n test images ---------------------------------------------------------
    step = max(1, len(test) // a.n)
    sums = dict.fromkeys(
        [
            "mass_high_norm",
            "peak_high_norm",
            "peak_shared",
            "peak_border",
            "entropy",
            "hit",
        ],
        0.0,
    )
    n_pairs = n_hit = n_img = 0
    check = 0.0
    for idx in range(0, len(test), step)[: a.n]:
        s, _, z = encode(idx)
        alpha = layer.attention(z)[0]  # (P, K)
        score = torch.sigmoid(layer.concept_logits(z))[0]  # (K,)
        check = max(check, float((score - stored[idx]).abs().max()))
        norm = z[0].norm(dim=-1)  # (P,)
        high = torch.zeros(p, dtype=torch.bool)
        high[norm.topk(a.top).indices] = True
        peaks = alpha.argmax(0)  # (K,)
        mode = int(peaks.mode().values)
        sums["mass_high_norm"] += float(alpha[high].sum(0).sum())
        sums["peak_high_norm"] += float(high[peaks].float().sum())
        sums["peak_shared"] += float((peaks == mode).float().sum())
        sums["peak_border"] += float(ring[peaks].float().sum())
        ent = -(alpha * alpha.clamp_min(1e-12).log()).sum(0) / math.log(p)
        sums["entropy"] += float(ent.sum())
        n_pairs += k_all
        n_img += 1
        mask = keypoint_mask(s.keypoints, len(ds.concept_names), grid)  # (K_ds, P)
        for k, j in enumerate(k_ds):
            if (
                j is not None
                and s.concepts is not None
                and s.concepts[j]
                and mask[j].any()
            ):
                sums["hit"] += float(mask[j][peaks[k]])
                n_hit += 1
    stats = {k: v / n_pairs for k, v in sums.items() if k != "hit"}
    stats |= {
        "pointing_game_present": sums["hit"] / max(n_hit, 1),
        "n_pointing_pairs": n_hit,
        "chance_high_norm": a.top / p,
        "chance_border": float(ring.float().mean()),
        "n_images": n_img,
        "n_concepts": k_all,
        "check_max_abs_diff": check,
        "run": a.run.name,
        "temperature": gen.temperature,
    }
    print(json.dumps(stats, indent=1), flush=True)

    # -- figures ---------------------------------------------------------------------------------
    concepts = [
        next(n for n in names if n.startswith(pre))
        for pre in PREFIXES
        if any(n.startswith(pre) for n in names)
    ]
    font = ImageFont.load_default(size=13)
    report = {"stats": stats, "concepts": concepts, "images": []}
    for path in a.image or IMAGES:
        idx = next((i for i, s in enumerate(test) if s.image.endswith(path)), None)
        if idx is None:
            continue
        s, pil, z = encode(idx)
        alpha, per_patch = layer.attention(z)[0], layer.linear(layer.normalize(z))[0]
        norm = z[0].norm(dim=-1)
        view, ops, (w, h) = view_of(bb, pil), input_geometry(tf), pil.size
        mask = keypoint_mask(s.keypoints, len(ds.concept_names), grid).view(
            -1, grid, grid
        )
        rows, entry = [], {"image": path, "concepts": []}
        for name in concepts:
            k = names.index(name)
            j = k_ds[k]
            rr, cc = mask[j].nonzero(as_tuple=True) if j is not None else ((), ())
            box = (
                ((int(rr.min()), int(cc.min())), (int(rr.max()), int(cc.max())))
                if len(rr)
                else None
            )
            key = name.removeprefix("has_").split("_")[0]
            points = s.parts.points.get(GROUP.get(key, key), []) if s.parts else []
            pts = map_points(points or np.zeros((0, 2)), (w, h), ops)
            dots = [(u * PANEL, v * PANEL) for u, v in pts if not np.isnan(u)]
            panels = []
            for m in (alpha[:, k], per_patch[:, k], norm):
                m = m.view(grid, grid)
                peak = divmod(int(m.argmax()), grid)
                panels.append(overlay(view, m.numpy(), grid, box, dots, peak))
            a_peak = divmod(int(alpha[:, k].argmax()), grid)
            entry["concepts"].append(
                {
                    "concept": name,
                    "label": int(s.concepts[j])
                    if (s.concepts is not None and j is not None)
                    else None,
                    "attention_peak": a_peak,
                    "attention_max": round(float(alpha[:, k].max()), 4),
                    "hit": bool(mask[j][a_peak]) if box is not None else None,
                }
            )
            rows.append((name, panels))
        report["images"].append(entry)
        top, left, gap = 22, 190, 6
        fig = Image.new(
            "RGB",
            (left + 3 * PANEL + 2 * gap, top + len(rows) * (PANEL + gap)),
            "white",
        )
        d = ImageDraw.Draw(fig)
        for c, title in enumerate(
            ["attention", "per-patch concept score", "token norm"]
        ):
            d.text((left + c * (PANEL + gap) + 4, 4), title, fill="black", font=font)
        for i, (name, panels) in enumerate(rows):
            y = top + i * (PANEL + gap)
            d.text(
                (6, y + PANEL // 2 - 8),
                name.removeprefix("has_"),
                fill="black",
                font=font,
            )
            for c, panel in enumerate(panels):
                fig.paste(panel, (left + c * (PANEL + gap), y))
        out = a.out / (Path(path).stem + ".png")
        fig.save(out, optimize=True)
        print(out, flush=True)
    (a.out / "attention_maps.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
