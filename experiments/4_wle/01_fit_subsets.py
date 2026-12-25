"""Fits the whitened language basis on subsets of the 16 languages.

Usage:
  python experiments/4_wle/01_fit_subsets.py --model xeus

For every subset in `phonint.wle.SUBSETS` and every block WLE edits, the
basis of `phonint.subspace.fit_whitened` is fitted on the probe's train frames
of that subset's languages only (``experiments/2_probe`` activations), at its
full rank (one less than its number of languages). Writes
``$PI_DATA/release/bases/<model>/whitened-<subset>_L<block>.safetensors`` and
``results/subset_bases_<model>.json`` (frames per language and the ridge).
"""

import argparse
import concurrent.futures
import multiprocessing
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import subspace
from phonint import wle
from phonint.data import ipapack

_G = {}


def fit_one(job):
    import threadpoolctl

    name, b = job
    classes = wle.SUBSETS[name]
    keep = np.isin(_G["lang"], classes) & _G["train"]
    X = np.asarray(_G["X"][keep, _G["layers"].index(b), :], dtype=np.float32)
    lab = _G["lang"][keep]
    with threadpoolctl.threadpool_limits(_G["threads"]):
        fit = subspace.fit_whitened(X, lab, classes)
    k = len(classes) - 1
    if np.abs(fit["B"].T @ fit["A"] - np.eye(k)).max() > 1e-6:
        raise RuntimeError(f"{name} L{b}: B^T A is not the identity.")
    fit["Sigma_w"] = None
    meta = {"model": _G["model"], "subset": name, "block": b}
    meta["ridge"] = fit["ridge"]
    subspace.save(
        subspace.basis_path(_G["model"], b, wle.construction(name)), fit, meta
    )
    return {
        "subset": name,
        "block": b,
        "rank": k,
        "ridge": fit["ridge"],
        "frames": {c: int((lab == c).sum()) for c in classes},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("xeus", "powsm"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    import torch

    man = ipapack.by_utt()
    d = torch.load(
        str(paths.work("2_probe", f"acts_{a.model}.pt")),
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    utt = [m["utt"] for m in d["meta"]]
    _G.update(
        model=a.model,
        threads=a.threads,
        X=d["X"],
        layers=[int(x) for x in d["layers"]],
        lang=np.array([man[u]["lang"] for u in utt]),
        train=np.array([man[u]["split"] == "train" for u in utt]),
    )
    jobs = [
        (name, b)
        for name in wle.SUBSETS
        for b in subspace.edited_blocks(a.model)
    ]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=a.workers, mp_context=multiprocessing.get_context("fork")
    ) as ex:
        rows = list(ex.map(fit_one, jobs))
    p = paths.write_json(
        paths.results("4_wle") / f"subset_bases_{a.model}.json",
        {"model": a.model, "subsets": wle.SUBSETS, "fits": rows},
    )
    print(f"{len(rows)} bases -> {p}")


if __name__ == "__main__":
    main()
