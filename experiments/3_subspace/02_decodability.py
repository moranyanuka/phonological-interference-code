"""Measures how much language each rank-k subspace holds (decodability).

Usage:
  python experiments/3_subspace/02_decodability.py --model xeus

At each block a probe is refitted inside the k subspace coordinates
(``B_k^T x``) on the training frames and read on the held-out frames, with the
probe's estimator (`phonint.probe`). Writes
``results/decodability_<model>.json``:
``per_block[i].decode.<raw|whitened|random>.<k>.prob``, the balanced mean
probability of the true language (chance 1/16), and ``acc``, the balanced
argmax accuracy. ``random`` is a random orthonormal basis of the same rank.
The refit's last digits depend on the BLAS thread count; the stored results
were computed with ``--threads 4``.
"""

import argparse
import concurrent.futures
import multiprocessing
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from phonint import paths
from phonint import probe
from phonint import subspace
from phonint.data import ipapack

K_RANDOM = (1, 3, 7, 15)
_G = {}


def decode(xtr, ytr, xte, yte):
    mu, sd = xtr.mean(0), xtr.std(0) + 1e-6
    m = probe.fit((xtr - mu) / sd, ytr)
    if list(m.classes_) != subspace.LANGS:
        raise RuntimeError(f"Probe classes {list(m.classes_)}.")
    p = m.predict_proba((xte - mu) / sd)
    yi = np.searchsorted(np.array(subspace.LANGS), yte)
    pt = p[np.arange(len(yi)), yi]
    ok = p.argmax(1) == yi
    per = [
        (float(pt[yte == x].mean()), float(ok[yte == x].mean()))
        for x in subspace.LANGS
    ]
    return {
        "prob": float(np.mean([v[0] for v in per])),
        "acc": float(np.mean([v[1] for v in per])),
    }


def run_block(job):
    import threadpoolctl

    with threadpoolctl.threadpool_limits(_G["threads"]):
        return _run_block(*job)


def _run_block(li, b):
    g = _G
    X = np.asarray(g["X"][:, li, :], dtype=np.float32)
    xtr, xte = X[g["tr"]], X[g["te"]]
    ytr, yte = g["lang"][g["tr"]], g["lang"][g["te"]]
    out = {}
    for cons in ("raw", "whitened"):
        bb = subspace.load(g["model"], b, cons).B.astype(np.float32)
        out[cons] = {
            k: decode(xtr @ bb[:, :k], ytr, xte @ bb[:, :k], yte)
            for k in range(1, subspace.RANK + 1)
        }
    out["random"] = {}
    for k in K_RANDOM:
        r = subspace.random_basis(X.shape[1], k, 1000 + k)
        out["random"][k] = decode(xtr @ r, ytr, xte @ r, yte)
    return {"layer": b, "decode": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("powsm", "xeus"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--threads", type=int, default=4, help="BLAS threads per worker"
    )
    a = ap.parse_args()

    import torch

    d = torch.load(
        str(paths.work("2_probe", f"acts_{a.model}.pt", make=False)),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    man = ipapack.by_utt()
    split = np.array([man[m["utt"]]["split"] for m in d["meta"]])
    layers = [int(k) for k in d["layers"]]
    _G.update(
        X=d["X"],
        tr=np.where(split == "train")[0],
        te=np.where(split == "test")[0],
        lang=np.array([man[m["utt"]]["lang"] for m in d["meta"]]),
        model=a.model,
        threads=a.threads,
    )
    jobs = [(layers.index(b), b) for b in range(subspace.N_BLOCKS[a.model])]
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        rows = list(ex.map(run_block, jobs))
    for r in rows:
        w = r["decode"]["whitened"]
        print(
            f"L{r['layer']}: whitened prob k1/7/15 {w[1]['prob']:.3f} "
            f"{w[7]['prob']:.3f} {w[15]['prob']:.3f}"
        )
    paths.write_json(
        paths.results("3_subspace") / f"decodability_{a.model}.json",
        {
            "model": a.model,
            "chance": 1 / len(subspace.LANGS),
            "n_train_frames": int(len(_G["tr"])),
            "n_test_frames": int(len(_G["te"])),
            "per_block": rows,
        },
    )


if __name__ == "__main__":
    main()
