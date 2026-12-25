"""Fits the language subspace of every encoder block, whitened and raw.

Usage:
  python experiments/3_subspace/01_fit_bases.py --model xeus

Reads the probe's frames (``work/2_probe/acts_<model>.pt``, written by
``experiments/2_probe/01_acts.py``) and keeps those of the 16,000 training
utterances. Per block it writes ``release/bases/<model>/{whitened,raw}_L<b>``
(`phonint.subspace.save`): centroids ``C``, their mean ``m``, ``V``, ``S`` and
``A``, ``B``; the whitened basis also stores ``Sigma_w``. Raw has
``A = B = V``, the orthonormal directions of the centred centroids. The
last digits of the whitened basis depend on the BLAS thread count; the
released bases were fitted with ``--threads 4``.
"""

import argparse
import concurrent.futures
import multiprocessing
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from phonint import paths
from phonint import subspace
from phonint.data import ipapack

_G = {}


def fit_block(job):
    import threadpoolctl

    li, b = job
    g = _G
    X = np.asarray(g["X"][g["tr"], li, :], dtype=np.float32)
    y = g["lang"]
    with threadpoolctl.threadpool_limits(g["threads"]):
        wh = subspace.fit_whitened(X, y)
        _, s, vt = subspace.fit_raw(X, y)
    q = vt.T.astype(np.float64)
    raw = {
        "classes": wh["classes"],
        "C": wh["C"],
        "m": wh["m"],
        "S": s.astype(np.float64),
        "V": q,
        "A": q,
        "B": q,
    }
    meta = {"model": g["model"], "block": b, "n_frames": len(X)}
    for cons, fit in (("whitened", wh), ("raw", raw)):
        extra = {"ridge": wh["ridge"]} if cons == "whitened" else {}
        subspace.save(
            subspace.basis_path(g["model"], b, cons),
            fit,
            {**meta, "construction": cons, **extra},
        )
    err = np.abs(wh["B"].T @ wh["A"] - np.eye(wh["A"].shape[1])).max()
    return b, float(err)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=sorted(subspace.START))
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
    utt = [m["utt"] for m in d["meta"]]
    if any(
        man[u]["lang"] != m["lang"] for u, m in zip(utt, d["meta"], strict=True)
    ):
        raise SystemExit("Frame languages disagree with the manifest.")
    tr = np.array([i for i, u in enumerate(utt) if man[u]["split"] == "train"])
    n_train = len({utt[i] for i in tr})
    if n_train != len(ipapack.rows(split="train")):
        raise SystemExit(f"{n_train} training utterances have frames.")
    layers = [int(k) for k in d["layers"]]
    blocks = range(subspace.N_BLOCKS[a.model])
    _G.update(
        X=d["X"],
        tr=tr,
        lang=np.array([man[utt[i]]["lang"] for i in tr]),
        model=a.model,
        threads=a.threads,
    )
    jobs = [(layers.index(b), b) for b in blocks]
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        for b, err in ex.map(fit_block, jobs):
            print(f"{a.model} L{b}: max |B^T A - I| = {err:.1e}", flush=True)
            if err > 1e-6:
                raise SystemExit(f"L{b}: B^T A is not the identity.")


if __name__ == "__main__":
    main()
