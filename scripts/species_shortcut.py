"""S1 of the CUB encoder study: is x -> c on CUB species recognition plus a lookup?

With class-level labels, the best possible concept predictor guesses the species and outputs its concept
vector. This script asks whether trained x -> c models do that, on predicted concepts that already exist:

- ``vgg16``: a saved run's ``concept_scores.pt`` (``--run-dir``; train, val and test);
- ``koh``: Koh et al.'s predicted concepts (Codalab bundle ``ConceptModel1__PredConcepts``, ``--koh-bundle``).

For each source it reports, on the test split:

1. ``eta2``: the share of the variance of each predicted concept that the species explains (between-species
   sum of squares / total), against the same share in CUB's per-image worker labels. With G species and
   N images, a concept with no species effect still scores about (G - 1) / (N - 1) (``eta2_chance``).
2. ``implied``: a multinomial logistic regression c -> y, fitted on train (L2 chosen on val), gives
   P(species | image); the implied concepts are P(species | image) @ class vectors. Direct and implied
   concepts are compared against the class labels and against the per-image worker labels (visible parts
   only), as accuracy, per-concept AUROC and per-image correlation.
3. ``within_species_auroc``: AUROC of a score for the worker label, counting only pairs of images of the
   same species (visible parts only). A species lookup scores 0.5; a score that follows the photo scores
   above it.
4. ``by_species_decoded``: concept accuracy split by whether the regression decodes the species correctly,
   and, for wrong decodes, the agreement with the predicted species' vector.

Usage (on Modal, CUB unpacked to /tmp/cub):
    python scripts/species_shortcut.py --run-dir /vol/ops/<launch>/runs/cub_vgg/<run>-s0 \
        --root /tmp/cub/CUB_200_2011 --split-dir data/CUB_processed/class_attr_data_10 \
        --koh-bundle 0xd4401d4db3554637a5de0f23362a6778 --out results/s1
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import tarfile
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cbm_eval.data.cub import CUB

SPLITS = ("train", "val", "test")
EPS = 1e-6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def as_prob(x: np.ndarray) -> np.ndarray:
    """Probabilities from probabilities or logits."""
    return x if (x.min() >= 0 and x.max() <= 1) else 1 / (1 + np.exp(-x))


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def rel(path: str) -> str:
    q = path.split("/")
    return "/".join(q[q.index("images") + 1 :])


def eta2(
    X: np.ndarray, y: np.ndarray, M: np.ndarray | None = None, G: int = 200
) -> dict:
    """Species share of the variance of each column of X (N, K), over the entries where M (N, K) is True."""
    M = np.ones_like(X, dtype=bool) if M is None else M
    Xm, Mf = np.where(M, X, 0.0), M.astype(np.float64)
    Y = np.eye(G)[y]  # (N, G)
    cnt, tot = Y.T @ Mf, Y.T @ Xm  # (G, K)
    grand = Xm.sum(0) / np.maximum(Mf.sum(0), 1)
    between = (cnt * (tot / np.maximum(cnt, 1) - grand) ** 2).sum(0)
    total = (Mf * (Xm - grand) ** 2).sum(0)
    per = np.where(total > 0, between / np.maximum(total, 1e-12), np.nan)
    n, g = Mf.sum(0), (cnt > 0).sum(0)
    return {
        "mean": float(np.nanmean(per)),
        "pooled": float(between.sum() / total.sum()),
        "chance_mean": float(np.mean((g - 1) / np.maximum(n - 1, 1))),
        "per_concept": per.tolist(),
    }


def auroc(
    score: np.ndarray,
    target: np.ndarray,
    M: np.ndarray,
    group: np.ndarray | None = None,
) -> dict:
    """Per-concept AUROC of score (N, K) for the binary target (N, K) over entries where M is True.

    With ``group`` (N,), only pairs inside one group count (pooled over groups). Ties count one half.
    """
    per, pairs = [], []
    g_all = np.zeros(len(score), dtype=int) if group is None else group
    for k in range(score.shape[1]):
        m = M[:, k]
        df = pd.DataFrame(
            {"g": g_all[m], "s": score[m, k], "t": target[m, k].astype(float)}
        )
        df["r"] = df.groupby("g")["s"].rank()
        df["rp"] = df["r"] * df["t"]
        agg = df.groupby("g").agg(npos=("t", "sum"), n=("t", "size"), rp=("rp", "sum"))
        u = agg.rp - agg.npos * (agg.npos + 1) / 2
        p = agg.npos * (agg.n - agg.npos)
        pairs.append(float(p.sum()))
        per.append(float(u.sum() / p.sum()) if p.sum() > 0 else np.nan)
    per_a, pairs_a = np.array(per), np.array(pairs)
    ok = pairs_a >= 50
    return {
        "mean": float(np.nanmean(per_a[ok])),
        "n_concepts": int(ok.sum()),
        "pairs": float(pairs_a.sum()),
        "per_concept": per,
    }


def fit_species(
    Z: dict[str, np.ndarray], y: dict[str, np.ndarray], G: int = 200
) -> tuple[np.ndarray, dict]:
    """Multinomial logistic regression on concept logits: fit on train, L2 chosen on val -> test P(y | c)."""
    mu, sd = Z["train"].mean(0), Z["train"].std(0) + 1e-6
    X = {s: torch.tensor((Z[s] - mu) / sd) for s in SPLITS}
    T = {s: torch.tensor(y[s]) for s in SPLITS}
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        W = torch.zeros(X["train"].shape[1], G, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(G, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], max_iter=500, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(X["train"] @ W + b, T["train"]) + lam * (W**2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            val = float(((X["val"] @ W + b).argmax(1) == T["val"]).double().mean())
            if best is None or val > best[0]:
                best = (val, lam, torch.softmax(X["test"] @ W + b, 1).numpy())
    val, lam, P = best
    return P, {
        "fit": "train",
        "lambda": lam,
        "val_acc": val,
        "test_acc": float((P.argmax(1) == y["test"]).mean()),
    }


def analyse(
    P: dict[str, np.ndarray],
    y: dict[str, np.ndarray],
    C: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
) -> dict:
    """All S1 measures for one source. P: split -> (N, K) probabilities; W, V: test worker labels, visibility."""
    yt, D = y["test"], P["test"]
    Yc = C[yt].astype(float)  # (N, K) class labels of the test images
    Ps, lr = fit_species({s: logit(P[s]) for s in SPLITS}, y)
    I = Ps @ C  # (N, K) implied concept probabilities
    pred = Ps.argmax(1)
    ok = pred == yt
    Bd, Bi = D > 0.5, I > 0.5
    ones = np.ones_like(D, dtype=bool)
    dc, ic = D - D.mean(1, keepdims=True), I - I.mean(1, keepdims=True)
    corr = (dc * ic).sum(1) / np.sqrt((dc**2).sum(1) * (ic**2).sum(1) + 1e-12)
    return {
        "n": {s: int(len(y[s])) for s in SPLITS},
        "species_lr": lr,
        "eta2": {
            "direct_prob": eta2(D, yt),
            "direct_logit": eta2(logit(D), yt),
            "implied": eta2(I, yt),
        },
        "implied_vs_direct": {
            "per_image_corr_mean": float(corr.mean()),
            "global_corr": float(np.corrcoef(D.ravel(), I.ravel())[0, 1]),
            "concept_acc_class_direct": float((Bd == Yc).mean()),
            "concept_acc_class_implied": float((Bi == Yc).mean()),
            "auroc_class_direct": auroc(D, Yc, ones)["mean"],
            "auroc_class_implied": auroc(I, Yc, ones)["mean"],
            "concept_acc_worker_direct": float((Bd == W)[V].mean()),
            "concept_acc_worker_implied": float((Bi == W)[V].mean()),
            "concept_acc_worker_class_labels": float((Yc == W)[V].mean()),
            "auroc_worker_direct": auroc(D, W, V)["mean"],
            "auroc_worker_implied": auroc(I, W, V)["mean"],
            "auroc_worker_class_labels": auroc(Yc, W, V)["mean"],
        },
        "within_species_auroc": {
            "direct": auroc(D, W, V, yt),
            "implied": auroc(I, W, V, yt),
        },
        "by_species_decoded": {
            "frac_correct": float(ok.mean()),
            "concept_acc_correct": float((Bd == Yc)[ok].mean()),
            "concept_acc_wrong": float((Bd == Yc)[~ok].mean()),
            "wrong_acc_vs_predicted_species": float(
                (Bd == C[pred].astype(bool))[~ok].mean()
            ),
            "wrong_acc_vs_true_species": float((Bd == Yc.astype(bool))[~ok].mean()),
        },
    }


def worker_labels(root: Path, ds: CUB) -> tuple[dict, dict]:
    """Per-image worker labels and visibility (certainty != 1) of the kept concepts, per split, in sample order."""
    path = root / "attributes" / "attributes.txt"
    path = (
        path if path.exists() else root.parent / "attributes.txt"
    )  # where the CUB loader also looks
    names = [
        n.strip()
        for _, n in (r.split(" ", 1) for r in path.read_text().split("\n") if r.strip())
    ]
    col = {n: i for i, n in enumerate(names)}
    keep = np.array([col[n] for n in ds.concept_names])
    ids = {
        p: int(i)
        for i, p in (
            r.split() for r in (root / "images.txt").read_text().split("\n") if r
        )
    }
    a = pd.read_csv(
        root / "attributes" / "image_attribute_labels.txt",
        sep=r"\s+",
        header=None,
        usecols=[0, 1, 2, 3],
        dtype=np.int64,
    ).to_numpy()
    present = np.zeros((max(ids.values()) + 1, len(names)), dtype=np.int8)
    visible = np.zeros_like(present, dtype=bool)
    present[a[:, 0], a[:, 1] - 1] = a[:, 2]
    visible[a[:, 0], a[:, 1] - 1] = a[:, 3] != 1
    W, V = {}, {}
    for s in SPLITS:
        rows = [ids[rel(x.image)] for x in ds.samples(s)]
        W[s], V[s] = present[rows][:, keep].astype(float), visible[rows][:, keep]
    return W, V


def koh_predictions(
    uuid: str, work: Path, order: dict[str, dict[str, int]], K: int
) -> dict[str, np.ndarray]:
    """Koh et al.'s predicted concept logits per split, rows in sample order."""
    url = f"https://worksheets.codalab.org/rest/bundles/{uuid}/contents/blob/"
    log("download", url)
    raw = urllib.request.urlopen(url, timeout=600).read()
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
        try:
            tf.extractall(
                work, filter="data"
            )  # refuses absolute paths and links out of `work`
        except TypeError:  # Python < 3.11.4 has no filter
            tf.extractall(work)
    out = {}
    for s in SPLITS:
        data = pickle.load(open(work / f"{s}.pkl", "rb"))
        P = np.full((len(order[s]), K), np.nan)
        for d in data:
            j = order[s].get(rel(d["img_path"]))
            if j is not None:
                P[j] = np.asarray(d["attribute_label"], dtype=np.float64)
        if np.isnan(P).any():
            raise ValueError(
                f"koh {s}: {int(np.isnan(P[:, 0]).sum())} rows not mapped to CUB images"
            )
        out[s] = as_prob(P)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--koh-bundle", default=None)
    ap.add_argument("--out", default="results/s1")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    save = lambda: (out / "s1.json").write_text(
        json.dumps(res, indent=1, default=float)
    )  # noqa: E731

    root = Path(a.root)
    ds = CUB(root=a.root, majority_vote="koh", split_dir=a.split_dir)
    C = ds.class_concepts().numpy().astype(int)
    y = {s: np.array([x.label for x in ds.samples(s)]) for s in SPLITS}
    order = {s: {rel(x.image): i for i, x in enumerate(ds.samples(s))} for s in SPLITS}
    W, V = worker_labels(root, ds)
    log("CUB", C.shape, {s: len(v) for s, v in y.items()})
    res["concepts"] = ds.concept_names
    res["worker_labels"] = {
        "eta2_all": eta2(W["test"], y["test"]),
        "eta2_visible": eta2(W["test"], y["test"], V["test"]),
        "visible_frac": float(V["test"].mean()),
    }
    log(
        "worker eta2",
        res["worker_labels"]["eta2_all"]["mean"],
        res["worker_labels"]["eta2_visible"]["mean"],
    )
    save()

    sources = {}
    if a.run_dir:
        S = torch.load(Path(a.run_dir) / "concept_scores.pt", map_location="cpu")
        sources["vgg16"] = lambda: {s: as_prob(S[s].double().numpy()) for s in SPLITS}
    if a.koh_bundle:
        sources["koh"] = lambda: koh_predictions(
            a.koh_bundle, Path("/tmp/koh_bundle"), order, C.shape[1]
        )
    for name, get in sources.items():
        try:
            P = get()
            for s in SPLITS:
                assert P[s].shape == (len(y[s]), C.shape[1]), (name, s, P[s].shape)
            res[name] = analyse(P, y, C, W["test"], V["test"])
            r = res[name]
            log(
                name,
                "lr",
                r["species_lr"],
                "eta2",
                r["eta2"]["direct_prob"]["mean"],
                "within",
                r["within_species_auroc"]["direct"]["mean"],
                r["implied_vs_direct"],
            )
        except Exception:
            res[name] = {"error": traceback.format_exc()}
            log(res[name]["error"])
        save()
    log("done")


if __name__ == "__main__":
    main()
