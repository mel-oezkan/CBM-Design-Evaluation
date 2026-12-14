"""One-off diagnosis of a fine-tuned sequential CBM run on CUB: why are its concepts wrong?

Reads a saved run (``model.pt``, ``encoder.pt``, ``concept_scores.pt``), rebuilds it with
``PipelineBuilder.load``, and writes ``analysis.json``, ``examples.json`` and example thumbnails to
``--out``. Analyses:

- concept quality per split, per concept, per body part and attribute type (accuracy, AUROC);
- class-level labels against CUB's per-image annotations and part visibility;
- per-class concept error against task accuracy, and what the misclassifications look like;
- the classifier on true class concept vectors (+-13.8 vs Koh et al.'s 5th/95th percentiles);
- inference on test images under other inputs: the bird's bounding box, a center crop and
  training-style random crops.

Usage (on Modal, CUB unpacked to /tmp/cub):
    python scripts/diagnose_concepts.py --run-dir /vol/ops/<launch>/runs/cub_vgg/<run>-s0 --out results/diag
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from cbm_eval.config import ExperimentConfig
from cbm_eval.data.cub import CUB, _group
from cbm_eval.pipeline import PipelineBuilder

EPS = 1e-6  # the logits generation's clamp: an intervened 0/1 becomes +-logit(1 - EPS)
TYPES = ("color", "shape", "pattern", "length", "size")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve via ranks; nan if one class is missing."""
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks over ties
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def balanced_acc(pred: np.ndarray, labels: np.ndarray) -> float:
    pos = labels == 1
    tpr = (pred[pos] == 1).mean() if pos.any() else np.nan
    tnr = (pred[~pos] == 0).mean() if (~pos).any() else np.nan
    return float(np.nanmean([tpr, tnr]))


def f1(pred: np.ndarray, labels: np.ndarray) -> float:
    tp = float(((pred == 1) & (labels == 1)).sum())
    fp = float(((pred == 1) & (labels == 0)).sum())
    fn = float(((pred == 0) & (labels == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = a.argsort().argsort(), b.argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])


def split_name(name: str) -> tuple[str, str]:
    """``has_bill_shape::dagger`` -> (part ``bill``, type ``shape``); whole-bird stems give part ``bird``."""
    stem = name.split("::", 1)[0].removeprefix("has_")
    words = stem.split("_")
    kind = words[-1] if words[-1] in TYPES else "other"
    part = "_".join(words[:-1]) if kind != "other" else stem
    return ("bird" if part in ("", "primary") else part), kind


def concept_quality(
    p: np.ndarray, y: np.ndarray, thr: float | np.ndarray = 0.5
) -> dict:
    """p, y (N, K) -> overall numbers for one split."""
    pred = (p > thr).astype(int)
    aucs = [auroc(p[:, k], y[:, k]) for k in range(y.shape[1])]
    return {
        "acc": float((pred == y).mean()),
        "acc_all_absent": float((y == 0).mean()),
        "balanced_acc": float(
            np.mean([balanced_acc(pred[:, k], y[:, k]) for k in range(y.shape[1])])
        ),
        "f1_micro": f1(pred.ravel(), y.ravel()),
        "mean_auroc": float(np.nanmean(aucs)),
        "pred_positive_rate": float(pred.mean()),
        "true_positive_rate": float(y.mean()),
        "recall": float(pred[y == 1].mean()),
        "specificity": float(1 - pred[y == 0].mean()),
    }


class Images(Dataset):
    """Test images under one input variant -> (3, 224, 224) normalized tensors (+ crop area fraction)."""

    def __init__(self, paths, boxes, variant: str, norm, seed: int = 0):
        self.paths, self.boxes, self.variant, self.norm, self.seed = (
            paths,
            boxes,
            variant,
            norm,
            seed,
        )

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        w, h = img.size
        frac, inside = 1.0, 1.0
        if self.variant == "bbox":
            x, y, bw, bh = self.boxes[i]
            m = 0.1
            l, t = max(0, x - m * bw), max(0, y - m * bh)
            r, b = min(w, x + (1 + m) * bw), min(h, y + (1 + m) * bh)
            img = img.crop((int(l), int(t), int(r), int(b)))
            frac = (r - l) * (b - t) / (w * h)
        elif self.variant == "center":
            img = T.CenterCrop(min(w, h))(img)
            frac = min(w, h) ** 2 / (w * h)
        elif self.variant == "randcrop":
            g = torch.Generator().manual_seed(self.seed * 100003 + i)
            state = torch.get_rng_state()
            torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=g)))
            t, l, ch, cw = T.RandomResizedCrop.get_params(
                img, (0.08, 1.0), (3 / 4, 4 / 3)
            )
            torch.set_rng_state(state)
            img = img.crop((l, t, l + cw, t + ch))
            frac = ch * cw / (w * h)
            x, y, bw, bh = self.boxes[i]  # share of the bird's box inside the crop
            ix = max(0.0, min(l + cw, x + bw) - max(l, x))
            iy = max(0.0, min(t + ch, y + bh) - max(t, y))
            inside = ix * iy / max(bw * bh, 1.0)
        x = T.Compose([T.Resize((224, 224)), T.ToTensor(), self.norm])(img)
        return x, torch.tensor([frac, inside], dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default="results/diag")
    ap.add_argument("--root", default=None, help="CUB root, if not the config's")
    ap.add_argument("--variants", default="full,bbox,center,randcrop")
    ap.add_argument("--randcrop-views", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-examples", type=int, default=4)
    a = ap.parse_args()

    run, out = Path(a.run_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}

    def save():
        (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))

    def step(name):
        def wrap(fn):
            log("step", name)
            try:
                res[name] = fn()
            except Exception:  # keep the other steps' results
                res[name] = {"error": traceback.format_exc()}
                log(res[name]["error"])
            save()
            return res[name]

        return wrap

    cfg_d = json.loads((run / "config.json").read_text())
    if a.root:
        cfg_d["dataset"]["root"] = a.root
    cfg = ExperimentConfig.from_dict(cfg_d)
    pb = PipelineBuilder(cfg)
    ctx = pb.context()
    cbm = pb.load(ctx, run)
    ds: CUB = ctx.dataset
    names = list(cbm.concepts.names)
    assert names == list(ds.concept_names)[: len(names)] or set(names) <= set(
        ds.concept_names
    )
    col = [list(ds.concept_names).index(n) for n in names]
    K, classes = len(names), list(ds.class_names)
    parts_of = [split_name(n) for n in names]
    groups = [
        ds._concept_groups[j] for j in col
    ]  # keypoint groups per concept ([] = whole bird)
    W = cbm.model.head.linear.weight.detach().cpu().double().numpy()  # (C, K)
    bvec = cbm.model.head.linear.bias.detach().cpu().double().numpy()
    class_vec = ds.class_concepts()[:, col].numpy().astype(int)  # (C, K)

    S, Y, L = {}, {}, {}
    for s in ("train", "val", "test"):
        smp = ds.samples(s)
        S[s] = cbm.concept_scores[s].detach().cpu().double().numpy()
        Y[s] = np.array([[x.concepts[j] for j in col] for x in smp], dtype=int)
        L[s] = np.array([x.label for x in smp])
    test = ds.samples("test")

    # CUB files for per-image annotations, boxes and ids
    r = Path(ds.root)
    rd = lambda p: [l.split() for l in p.read_text().splitlines() if l.strip()]  # noqa: E731
    id_of = {str(r / "images" / p): int(i) for i, p in rd(r / "images.txt")}
    boxes = {
        int(row[0]): tuple(map(float, row[1:5])) for row in rd(r / "bounding_boxes.txt")
    }
    attr_path = r / "attributes" / "attributes.txt"
    attr_rows = rd(attr_path if attr_path.exists() else r.parent / "attributes.txt")
    attr_id = {n: int(i) - 1 for i, n in attr_rows}
    test_ids = [id_of[x.image] for x in test]
    log("loaded", K, "concepts,", len(classes), "classes,", {s: len(L[s]) for s in L})

    # raw concept logits and the classifier, from the stored scores
    def logits_of(p):
        return np.log(np.clip(p, 1e-12, 1)) - np.log(np.clip(1 - p, 1e-12, 1))

    def classify(z):
        return z @ W.T + bvec

    @step("sanity")
    def _():
        z = logits_of(S["test"])
        acc = float((classify(z).argmax(1) == L["test"]).mean())
        return {
            "test_acc_from_stored_scores": acc,
            "saturated_frac": float((np.abs(z) > 20).mean()),
        }

    @step("concepts_by_split")
    def _():
        return {s: concept_quality(S[s], Y[s]) for s in S}

    @step("logit_range")
    def _():
        z = logits_of(S["train"])
        q = np.percentile(z, [1, 5, 25, 50, 75, 95, 99])
        return {
            "train_percentiles_all": dict(
                zip(["p1", "p5", "p25", "p50", "p75", "p95", "p99"], q.tolist())
            ),
            "mean_p5": float(np.percentile(z, 5, axis=0).mean()),
            "mean_p95": float(np.percentile(z, 95, axis=0).mean()),
            "intervened_value": float(np.log((1 - EPS) / EPS)),
        }

    @step("per_concept")
    def _():
        p, y = S["test"], Y["test"]
        rows = []
        for k, n in enumerate(names):
            pred = (p[:, k] > 0.5).astype(int)
            part, kind = parts_of[k]
            rows.append(
                {
                    "name": n,
                    "part": part,
                    "type": kind,
                    "pos_rate": float(y[:, k].mean()),
                    "acc": float((pred == y[:, k]).mean()),
                    "auroc": auroc(p[:, k], y[:, k]),
                    "balanced_acc": balanced_acc(pred, y[:, k]),
                    "recall": float(pred[y[:, k] == 1].mean()),
                    "pred_pos_rate": float(pred.mean()),
                }
            )
        return rows

    @step("by_part_and_type")
    def _():
        rows = res["per_concept"]
        out_ = {}
        for key in ("part", "type"):
            agg = {}
            for g in sorted({x[key] for x in rows}):
                sel = [x for x in rows if x[key] == g]
                agg[g] = {
                    "n": len(sel),
                    "mean_auroc": float(np.nanmean([x["auroc"] for x in sel])),
                    "mean_balanced_acc": float(
                        np.mean([x["balanced_acc"] for x in sel])
                    ),
                    "mean_recall": float(np.mean([x["recall"] for x in sel])),
                }
            out_[key] = agg
        aucs = np.array([x["auroc"] for x in rows])
        pos = np.array([x["pos_rate"] for x in rows])
        out_["auroc_vs_pos_rate_spearman"] = spearman(aucs, pos)
        return out_

    @step("thresholds")
    def _():
        pv, yv = S["val"], Y["val"]
        grid = np.linspace(0.02, 0.98, 49)
        best = np.array(
            [
                grid[np.argmax([((pv[:, k] > t) == yv[:, k]).mean() for t in grid])]
                for k in range(K)
            ]
        )
        bal = np.array(
            [
                grid[
                    np.argmax(
                        [
                            balanced_acc((pv[:, k] > t).astype(int), yv[:, k])
                            for t in grid
                        ]
                    )
                ]
                for k in range(K)
            ]
        )
        return {
            "test_at_0.5": concept_quality(S["test"], Y["test"]),
            "test_at_val_acc_thresholds": concept_quality(S["test"], Y["test"], best),
            "test_at_val_balanced_thresholds": concept_quality(
                S["test"], Y["test"], bal
            ),
            "median_acc_threshold": float(np.median(best)),
        }

    @step("labels_vs_images")
    def _():
        """Class-level labels against CUB's per-image annotations on the test images."""
        import pandas as pd

        a_ = pd.read_csv(
            r / "attributes" / "image_attribute_labels.txt",
            sep=r"\s+",
            header=None,
            usecols=[0, 1, 2, 3],
            dtype=np.int64,
        ).to_numpy()
        n_img = max(id_of.values()) + 1
        present = np.zeros((n_img, 312), dtype=np.int8)
        notvis = np.zeros((n_img, 312), dtype=bool)
        present[a_[:, 0], a_[:, 1] - 1] = a_[:, 2]
        notvis[a_[:, 0], a_[:, 1] - 1] = a_[:, 3] == 1
        aid = [attr_id[n] for n in names]
        P, NV = present[test_ids][:, aid], notvis[test_ids][:, aid]
        y, p = Y["test"], S["test"]
        pred = (p > 0.5).astype(int)
        vis = ~NV
        # keypoint visibility of the concept's body part
        kp = np.ones_like(y, dtype=bool)
        for k, gs in enumerate(groups):
            if gs:
                kp[:, k] = [
                    any(g in (x.parts.points if x.parts else {}) for g in gs)
                    for x in test
                ]
        np.save(out / "test_part_visible.npy", kp)
        return {
            "class_label_agrees_with_image_label": float((P == y).mean()),
            "class_label_agrees_where_visible": float((P == y)[vis].mean()),
            "class_positives_marked_not_visible": float(NV[y == 1].mean()),
            "class_positives_image_says_absent_visible": float(
                ((P == 0) & vis)[y == 1].mean()
            ),
            "class_negatives_image_says_present": float((P == 1)[y == 0].mean()),
            "model_acc_vs_class_labels": float((pred == y).mean()),
            "model_acc_vs_image_labels_visible": float((pred == P)[vis].mean()),
            "image_labels_all_absent_acc_visible": float((P == 0)[vis].mean()),
            "model_auroc_vs_image_labels_visible": float(
                np.nanmean(
                    [
                        auroc(p[vis[:, k], k], P[vis[:, k], k])
                        for k in range(K)
                        if vis[:, k].sum() > 20
                    ]
                )
            ),
            "part_visible_frac": float(
                kp[:, [k for k, g in enumerate(groups) if g]].mean()
            ),
            "recall_part_visible": float(pred[(y == 1) & kp].mean()),
            "recall_part_not_visible": float(pred[(y == 1) & ~kp].mean()),
            "acc_part_visible": float((pred == y)[kp].mean()),
            "acc_part_not_visible": float((pred == y)[~kp].mean()),
            "recall_image_visible": float(pred[(y == 1) & vis].mean()),
            "recall_image_not_visible": float(pred[(y == 1) & NV].mean()),
        }

    @step("classes")
    def _():
        p, y, lab = S["test"], Y["test"], L["test"]
        z = logits_of(p)
        pc = classify(z).argmax(1)
        cerr = ((p > 0.5) != y).mean(1)  # per image
        per_c = []
        for c in range(len(classes)):
            m = lab == c
            per_c.append(
                {
                    "class": classes[c],
                    "n": int(m.sum()),
                    "task_acc": float((pc[m] == c).mean()),
                    "concept_err": float(cerr[m].mean()),
                }
            )
        ta, ce = (
            np.array([x["task_acc"] for x in per_c]),
            np.array([x["concept_err"] for x in per_c]),
        )
        # class concept vectors: how separable are the classes at all?
        D = (class_vec[:, None, :] != class_vec[None, :, :]).sum(-1)
        np.fill_diagonal(D, 10**6)
        nn_d = D.min(1)
        # nearest-class decoding from predicted probabilities (log-likelihood of each class vector)
        lp, lq = np.log(np.clip(p, 1e-6, 1)), np.log(np.clip(1 - p, 1e-6, 1))
        ll = lp @ class_vec.T + lq @ (1 - class_vec).T
        nearest = ll.argmax(1)
        # misclassifications
        wrong = pc != lab
        genus = [c.split()[-1] for c in classes]
        same_genus = np.array(
            [genus[a_] == genus[b_] for a_, b_ in zip(lab[wrong], pc[wrong])]
        )
        chance_genus = float(
            np.mean(
                [
                    genus[i] == genus[j]
                    for i in range(len(classes))
                    for j in range(len(classes))
                    if i != j
                ]
            )
        )
        Dm = (class_vec[lab[wrong]] != class_vec[pc[wrong]]).sum(1)
        q = np.quantile(cerr, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
        by_q = []
        for i in range(5):
            m = (cerr >= q[i]) & (cerr <= q[i + 1] if i == 4 else cerr < q[i + 1])
            by_q.append(
                {
                    "concept_err_lo": float(q[i]),
                    "concept_err_hi": float(q[i + 1]),
                    "n": int(m.sum()),
                    "task_acc": float((pc[m] == lab[m]).mean()),
                    "nearest_class_acc": float((nearest[m] == lab[m]).mean()),
                }
            )
        pairs = Counter(
            (classes[a_], classes[b_]) for a_, b_ in zip(lab[wrong], pc[wrong])
        ).most_common(15)
        return {
            "task_acc": float((pc == lab).mean()),
            "nearest_class_acc": float((nearest == lab).mean()),
            "concept_err_correct": float(cerr[~wrong].mean()),
            "concept_err_wrong": float(cerr[wrong].mean()),
            "spearman_class_task_acc_vs_concept_err": spearman(ta, -ce),
            "class_vectors_unique": int(len({tuple(v) for v in class_vec})),
            "class_nn_hamming_hist": {
                int(d): int(n) for d, n in sorted(Counter(nn_d.tolist()).items())
            },
            "class_pair_mean_hamming": float(D[D < 10**6].mean()),
            "wrong_same_genus": float(same_genus.mean()),
            "chance_same_genus": chance_genus,
            "wrong_hamming_true_vs_pred_class_mean": float(Dm.mean()),
            "by_concept_err_quintile": by_q,
            "top_confusions": [{"true": t, "pred": pp, "n": n} for (t, pp), n in pairs],
            "pred_class_entropy_bits": float(
                -sum(
                    (c / len(pc)) * np.log2(c / len(pc))
                    for c in Counter(pc.tolist()).values()
                )
            ),
            "n_distinct_pred_classes": int(len(set(pc.tolist()))),
            "worst_classes": sorted(per_c, key=lambda x: x["task_acc"])[:10],
            "best_classes": sorted(per_c, key=lambda x: -x["task_acc"])[:10],
            "per_class": per_c,
        }

    @step("head_on_true_class_vectors")
    def _():
        zt = logits_of(S["train"])
        lo, hi = np.percentile(zt, 5, axis=0), np.percentile(zt, 95, axis=0)
        v13 = np.log((1 - EPS) / EPS)
        out_ = {}
        for name, z in {
            "pm13.8": np.where(class_vec == 1, v13, -v13),
            "percentile_5_95": np.where(class_vec == 1, hi, lo),
            "train_mean_logits_per_class": np.stack(
                [zt[L["train"] == c].mean(0) for c in range(len(classes))]
            ),
        }.items():
            out_[name] = float(
                (classify(z).argmax(1) == np.arange(len(classes))).mean()
            )
        # full-test interventions with both replacement values
        p, y, lab = S["test"], Y["test"], L["test"]
        z = logits_of(p)
        g = np.random.default_rng(0)
        curves = {}
        for name, (vpos, vneg) in {
            "pm13.8": (v13, -v13),
            "percentile_5_95": (hi, lo),
        }.items():
            vals = np.where(y == 1, vpos, vneg)
            row = {}
            for f in (0, 0.1, 0.25, 0.5, 1.0):
                n = round(f * K)
                accs = []
                for _ in range(5 if 0 < n < K else 1):
                    cols = g.permutation(K)[:n]
                    zz = z.copy()
                    zz[:, cols] = vals[:, cols]
                    accs.append(float((classify(zz).argmax(1) == lab).mean()))
                row[str(f)] = float(np.mean(accs))
            curves[name] = row
        out_["intervention_curves"] = curves
        out_["head_weight_norm_per_class_mean"] = float(
            np.linalg.norm(W, axis=1).mean()
        )
        out_["head_logit_scale_on_test"] = float(np.abs(classify(z)).mean())
        return out_

    @step("examples")
    def _():
        p, y, lab = S["test"], Y["test"], L["test"]
        pc = classify(logits_of(p))
        prob = np.exp(pc - pc.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        pred = pc.argmax(1)
        cerr = ((p > 0.5) != y).mean(1)
        kp = np.load(out / "test_part_visible.npy")
        hidden_pos = ((y == 1) & ~kp).sum(1)
        med = lambda m: int(
            np.flatnonzero(m)[np.argmin(np.abs(cerr[m] - np.median(cerr[m])))]
        )  # noqa: E731
        right, wrong = pred == lab, pred != lab
        picks = {
            "correct, typical concept error": med(right),
            "wrong, high concept error": med(wrong & (cerr >= np.quantile(cerr, 0.8))),
            "wrong, low concept error": med(wrong & (cerr <= np.quantile(cerr, 0.2))),
            "many labelled parts hidden": int(np.argmax(hidden_pos)),
        }
        exdir = out / "examples"
        exdir.mkdir(exist_ok=True)
        ex = []
        for i, (why, n) in enumerate(picks.items()):
            img = Image.open(test[n].image).convert("RGB")
            img.thumbnail((320, 320))
            fname = f"example_{i + 1}.jpg"
            img.save(exdir / fname, quality=85)

            def rows(sel, order):
                ks = np.flatnonzero(sel)
                ks = ks[np.argsort(order[ks])][:8]
                return [
                    {
                        "concept": names[k],
                        "p": round(float(p[n, k]), 3),
                        "part_visible": bool(kp[n, k]),
                    }
                    for k in ks
                ]

            ex.append(
                {
                    "why": why,
                    "file": fname,
                    "image": test[n].image.split("images/")[-1],
                    "true_class": classes[lab[n]],
                    "pred_class": classes[pred[n]],
                    "pred_prob": round(float(prob[n, pred[n]]), 3),
                    "true_class_prob": round(float(prob[n, lab[n]]), 3),
                    "concept_err": round(float(cerr[n]), 3),
                    "n_true_concepts": int(y[n].sum()),
                    "n_pred_concepts": int((p[n] > 0.5).sum()),
                    "hit": rows((y[n] == 1) & (p[n] > 0.5), -p[n]),
                    "missed": rows((y[n] == 1) & (p[n] <= 0.5), p[n]),
                    "false_alarm": rows((y[n] == 0) & (p[n] > 0.5), -p[n]),
                    "pred_class_concepts_not_in_true": [
                        names[k]
                        for k in np.flatnonzero(
                            (class_vec[pred[n]] == 1) & (class_vec[lab[n]] == 0)
                        )
                    ][:8],
                }
            )
        (out / "examples.json").write_text(json.dumps(ex, indent=1))
        return {"n": len(ex)}

    # inference on test images under other inputs (needs the encoder; GPU)
    enc = cbm.encoder
    if enc is None:
        log("no fine-tuned encoder in the run; skipping inference")
        return
    dev = next(enc.parameters()).device
    norm = ctx.backbone.norm
    paths = [x.image for x in test]
    bxs = [boxes[i] for i in test_ids]
    kp = (
        np.load(out / "test_part_visible.npy")
        if (out / "test_part_visible.npy").exists()
        else None
    )

    def run_variant(v: str, view: int) -> dict:
        t0 = time.time()
        dl = DataLoader(
            Images(paths, bxs, v, norm, seed=view),
            batch_size=a.batch_size,
            num_workers=a.workers,
            shuffle=False,
        )
        ps, meta = [], []
        with torch.no_grad():
            for x, m in dl:
                feats = (
                    enc(x.to(dev)).float().cpu()
                )  # the concept layer stays on the CPU after load
                ps.append(torch.sigmoid(cbm.model.layer.concept_logits(feats)).double())
                meta.append(m)
        p, meta = torch.cat(ps).numpy(), torch.cat(meta).numpy()
        y = Y["test"]
        q = concept_quality(p, y)
        q["task_acc"] = float((classify(logits_of(p)).argmax(1) == L["test"]).mean())
        q["seconds"] = round(time.time() - t0, 1)
        q["mean_area_frac"] = float(meta[:, 0].mean())
        if v == "full":
            q["max_abs_diff_vs_stored"] = float(np.abs(p - S["test"]).max())
        if v == "randcrop":
            err, inside = ((p > 0.5) != y).mean(1), meta[:, 1]
            bins = [0, 0.25, 0.5, 0.75, 0.99, 1.01]
            q["concept_err_by_bird_inside_crop"] = []
            for lo, hi in zip(bins[:-1], bins[1:]):
                m = (inside >= lo) & (inside < hi)
                q["concept_err_by_bird_inside_crop"].append(
                    {
                        "lo": lo,
                        "hi": hi,
                        "n": int(m.sum()),
                        "concept_err": float(err[m].mean()) if m.any() else None,
                    }
                )
            q["mean_bird_inside_crop"] = float(inside.mean())
        if kp is not None:
            q["recall_part_visible"] = float(
                ((p > 0.5).astype(int))[(y == 1) & kp].mean()
            )
        return q

    variants = {}
    for v in a.variants.split(","):
        views = a.randcrop_views if v == "randcrop" else 1
        for view in range(views):
            tag = v if views == 1 else f"{v}{view}"
            try:
                variants[tag] = run_variant(v, view)
            except Exception:  # keep the other variants
                variants[tag] = {"error": traceback.format_exc()}
            log("variant", tag, json.dumps(variants[tag]))
            res["inference"] = variants
            save()
    log("done")


if __name__ == "__main__":
    main()
