"""One-off: decode CUB species from predicted concepts, to test whether sparsity-aware decoding helps.

Decoders match a test image's predicted concepts (K = 112) against the 200 class-level concept vectors:

- ``hamming``: nearest class vector on the binarized prediction (p > 0.5), every bit counts the same;
- ``jaccard``: overlap of the predicted and the class's present concepts only;
- ``lik_binary``: Bernoulli likelihood of the binarized prediction, with per-concept hit and false-alarm
  rates fitted on the fit split (val if present, else train);
- ``lik_soft``: sum over concepts of log p (class has it) or log(1 - p) (class lacks it), p as predicted;
- ``gauss_logit``: per-concept Gaussians of the logit given the class bit, fitted on the fit split.

For comparison, ``independent_*`` re-draws each test image's bits independently from the true class vector
with the same per-concept rates: the gap to the real numbers shows how much correlated errors cost.

Sources: a saved run's ``concept_scores.pt`` (``--run-dir``) and, optionally, Koh et al.'s Codalab bundle
of predicted concepts (``--koh-bundle``, e.g. ConceptModel1__PredConcepts), whose layout is not documented:
the script lists its files and decodes every split it can map to CUB images.

Usage (on Modal, CUB unpacked to /tmp/cub):
    python scripts/decode_concepts.py --run-dir /vol/ops/<launch>/runs/cub_vgg/<run>-s0 \
        --root /tmp/cub/CUB_200_2011 --split-dir data/CUB_processed/class_attr_data_10 \
        --koh-bundle 0xd4401d4db3554637a5de0f23362a6778 --out results/decode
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
import torch

from cbm_eval.data.cub import CUB


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def as_prob(x: np.ndarray) -> np.ndarray:
    """Probabilities from probabilities or logits."""
    return x if (x.min() >= 0 and x.max() <= 1) else 1 / (1 + np.exp(-x))


def decode(P_fit, y_fit, P_te, y_te, C, seed: int = 0) -> dict:
    """Species accuracy of each decoder; P_* are (N, K) probabilities, C the (200, K) class vectors."""
    Cf = C.astype(np.float64)
    Y_fit, Y_te = C[y_fit], C[y_te]
    B_fit, B_te = (P_fit > 0.5).astype(np.float64), (P_te > 0.5).astype(np.float64)
    acc = lambda s: float((s.argmax(1) == y_te).mean())  # noqa: E731
    tp = (((B_fit == 1) & (Y_fit == 1)).sum(0) + 1) / ((Y_fit == 1).sum(0) + 2)
    fp = (((B_fit == 1) & (Y_fit == 0)).sum(0) + 1) / ((Y_fit == 0).sum(0) + 2)

    def lik(B, tp, fp):
        l1 = B * np.log(tp) + (1 - B) * np.log(1 - tp)
        l0 = B * np.log(fp) + (1 - B) * np.log(1 - fp)
        return l1 @ Cf.T + l0 @ (1 - Cf).T

    def hamming(B):
        return -(B @ (1 - Cf).T + (1 - B) @ Cf.T)

    def jaccard(B):
        inter = B @ Cf.T
        return inter / np.maximum(B.sum(1, keepdims=True) + Cf.sum(1)[None] - inter, 1)

    p = np.clip(P_te, 1e-4, 1 - 1e-4)
    z_fit = np.log(np.clip(P_fit, 1e-6, 1 - 1e-6) / np.clip(1 - P_fit, 1e-6, 1))
    z_te = np.log(np.clip(P_te, 1e-6, 1 - 1e-6) / np.clip(1 - P_te, 1e-6, 1))
    g = {}
    for b in (0, 1):
        m = Y_fit == b
        cnt = np.maximum(m.sum(0), 1)
        mu = (z_fit * m).sum(0) / cnt
        sd = np.sqrt((((z_fit - mu) ** 2) * m).sum(0) / cnt) + 0.1
        g[b] = -0.5 * ((z_te - mu) / sd) ** 2 - np.log(
            sd
        )  # (N, K) log density of each bit value
    rng = np.random.default_rng(seed)
    B_ind = np.where(
        Y_te == 1, rng.random(Y_te.shape) < tp, rng.random(Y_te.shape) < fp
    ).astype(np.float64)
    ham = (B_te != Y_te).sum(1)
    d_all = -hamming(B_te)  # (N, 200) Hamming distance to every class
    own = d_all[np.arange(len(y_te)), y_te]
    d_all[np.arange(len(y_te)), y_te] = 1e9
    return {
        "n_fit": int(len(y_fit)),
        "n_test": int(len(y_te)),
        "concept_acc": float((B_te == Y_te).mean()),
        "recall": float(((B_te == 1) & (Y_te == 1)).sum() / (Y_te == 1).sum()),
        "false_alarm_rate": float(
            ((B_te == 1) & (Y_te == 0)).sum() / (Y_te == 0).sum()
        ),
        "wrong_bits_per_image": float(ham.mean()),
        "closer_to_other_class": float((d_all.min(1) < own).mean()),
        "hamming": acc(hamming(B_te)),
        "jaccard": acc(jaccard(B_te)),
        "lik_binary": acc(lik(B_te, tp, fp)),
        "lik_soft": acc(np.log(p) @ Cf.T + np.log(1 - p) @ (1 - Cf).T),
        "gauss_logit": acc(g[1] @ Cf.T + g[0] @ (1 - Cf).T),
        "independent_hamming": acc(hamming(B_ind)),
        "independent_lik_binary": acc(lik(B_ind, tp, fp)),
    }


def rel(path: str) -> str:
    q = path.split("/")
    return "/".join(q[q.index("images") + 1 :])


def koh_bundle(
    uuid: str, work: Path, ds: CUB, order: dict[str, dict[str, int]], C, labels
) -> dict:
    """Download the bundle, list it, and decode every pickled split whose rows map to CUB images."""
    url = f"https://worksheets.codalab.org/rest/bundles/{uuid}/contents/blob/"
    log("download", url)
    raw = urllib.request.urlopen(url, timeout=600).read()
    log("downloaded", len(raw), "bytes")
    work.mkdir(parents=True, exist_ok=True)
    info: dict = {"bytes": len(raw), "files": {}}
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
            try:
                tf.extractall(
                    work, filter="data"
                )  # refuses absolute paths and links out of `work`
            except TypeError:  # Python < 3.11.4 has no filter
                tf.extractall(work)
    except tarfile.ReadError:
        (work / "blob").write_bytes(raw)
    files = sorted(p for p in work.rglob("*") if p.is_file())
    info["files"] = {str(p.relative_to(work)): p.stat().st_size for p in files}
    log("bundle files:", info["files"])
    preds: dict[str, np.ndarray] = {}
    for p in files:
        if p.suffix not in (".pkl", ".pickle"):
            continue
        split = next((s for s in ("train", "val", "test") if s in p.stem), None)
        try:
            data = pickle.load(open(p, "rb"))
        except Exception:
            info["files"][str(p.relative_to(work))] = {
                "error": traceback.format_exc(limit=1)
            }
            continue
        shape = {
            "type": type(data).__name__,
            "len": len(data) if hasattr(data, "__len__") else None,
        }
        if isinstance(data, list) and data and isinstance(data[0], dict):
            shape["keys"] = sorted(data[0])
            shape["first"] = {
                k: (v if not isinstance(v, list) else f"list[{len(v)}] {v[:3]}")
                for k, v in data[0].items()
            }
        info.setdefault("pickles", {})[str(p.relative_to(work))] = shape
        log("pickle", p.name, shape)
        if split is None or not (
            isinstance(data, list) and data and "img_path" in data[0]
        ):
            continue
        key = "attribute_label" if "attribute_label" in data[0] else None
        if key is None or len(data[0][key]) != C.shape[1]:
            continue
        idx = order.get(split, {})
        P = np.full((len(idx), C.shape[1]), np.nan)
        for d in data:
            j = idx.get(rel(d["img_path"]))
            if j is not None:
                P[j] = np.asarray(d[key], dtype=np.float64)
        info.setdefault("mapped", {})[split] = int((~np.isnan(P[:, 0])).sum())
        vals = np.asarray(data[0][key], dtype=np.float64)
        if np.isnan(P).any() or set(np.unique(vals)) <= {0.0, 1.0}:
            log("skip", split, "unmapped rows or binary labels (not predictions)")
            continue
        preds[split] = as_prob(P)
    if "test" in preds:
        fit = "val" if "val" in preds else "train" if "train" in preds else None
        if fit:
            info["decode"] = decode(
                preds[fit], labels[fit], preds["test"], labels["test"], C
            )
            info["decode"]["fit_split"] = fit
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--koh-bundle", default=None)
    ap.add_argument("--out", default="results/decode")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res: dict = {}
    save = lambda: (out / "decode.json").write_text(
        json.dumps(res, indent=1, default=float)
    )  # noqa: E731

    ds = CUB(root=a.root, majority_vote="koh", split_dir=a.split_dir)
    C = ds.class_concepts().numpy().astype(int)
    labels = {
        s: np.array([x.label for x in ds.samples(s)]) for s in ("train", "val", "test")
    }
    order = {
        s: {rel(x.image): i for i, x in enumerate(ds.samples(s))}
        for s in ("train", "val", "test")
    }
    log("CUB", C.shape, {s: len(v) for s, v in labels.items()})

    try:
        S = torch.load(Path(a.run_dir) / "concept_scores.pt", map_location="cpu")
        P = {s: as_prob(S[s].double().numpy()) for s in ("val", "test")}
        assert P["test"].shape == (len(labels["test"]), C.shape[1]), P["test"].shape
        res["vgg16_run"] = decode(P["val"], labels["val"], P["test"], labels["test"], C)
        res["vgg16_run"]["fit_split"] = "val"
        log("vgg16", res["vgg16_run"])
    except Exception:
        res["vgg16_run"] = {"error": traceback.format_exc()}
        log(res["vgg16_run"]["error"])
    save()

    if a.koh_bundle:
        try:
            res["koh_bundle"] = koh_bundle(
                a.koh_bundle, Path("/tmp/koh_bundle"), ds, order, C, labels
            )
            log("koh", res["koh_bundle"].get("decode"))
        except Exception:
            res["koh_bundle"] = {"error": traceback.format_exc()}
            log(res["koh_bundle"]["error"])
        save()
    log("done")


if __name__ == "__main__":
    main()
