"""Reads every encoder layer at the probe's frames of the IPAPack++ set.

Usage:
  python experiments/2_probe/01_acts.py --model powsm [--shard I --nshard N]
  python experiments/2_probe/01_acts.py --model powsm --merge N
  python experiments/2_probe/01_acts.py --model powsm --sample 20 --out F

Each utterance is encoded once, alone, and the frames listed by
``phonint.data.ipapack.frames(model)`` are kept at every layer (-1 is the
encoder input, ``n_blocks`` the final output), stored fp16. Shards take every
N-th utterance; ``--merge`` joins them in frame-index order. ``--sample K``
reads K utterances spread evenly over the index, for checks.

Writes ``$PI_DATA/work/2_probe/acts_<model>.pt``: ``{X: (N, L, D), layers,
meta: [{utt, lang, phone, frame}]}``.
"""

import argparse
import collections
import os
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import models
from phonint import paths
from phonint.data import ipapack

SECTION = "2_probe"


def acts_path(model, shard=None, nshard=None):
    tail = "" if shard is None else f".s{shard}of{nshard}"
    return paths.work(SECTION, f"acts_{model}{tail}.pt")


def index(model):
    """Returns ``(rows, {utt: [row ids]})``, utterances in first-row order."""
    rows = ipapack.frames(model)
    by = collections.OrderedDict()
    for i, (u, _, _) in enumerate(rows):
        by.setdefault(u, []).append(i)
    return rows, by


def read(model, utts, by, rows, device):
    import torch

    mod = models.get(model)
    m = mod.load(device=device)
    man = ipapack.by_utt()
    ids, X, layers = [], [], None
    for n, u in enumerate(utts, 1):
        wav, sr = ipapack.load(man[u])
        o = mod.encode(m, wav, sr, layers=None, want_ctc=False)
        layers = o["layers"]
        for i in by[u]:
            j = rows[i][1]
            if j >= o["n_frames"]:
                raise SystemExit(f"{u}: frame {j} of {o['n_frames']}")
            X.append(o["H"][:, j, :].astype(np.float16))
            ids.append(i)
        if n % 500 == 0 or n == len(utts):
            print(f"  {n}/{len(utts)} utterances", flush=True)
    return {"X": torch.from_numpy(np.stack(X)), "ids": ids, "layers": layers}


def finish(model, parts, rows, dst):
    import torch

    man = ipapack.by_utt()
    ids = [i for p in parts for i in p["ids"]]
    X = torch.cat([p["X"] for p in parts])
    order = np.argsort(np.asarray(ids), kind="stable")
    meta = []
    for k in order:
        u, j, ph = rows[ids[k]]
        meta.append({"utt": u, "lang": man[u]["lang"], "phone": ph, "frame": j})
    out = {
        "X": X[torch.from_numpy(order)],
        "layers": parts[0]["layers"],
        "meta": meta,
        "rows": sorted(ids),
    }
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out, str(tmp))
    os.replace(tmp, dst)
    print(f"{X.shape[0]} rows x {X.shape[1]} layers x {X.shape[2]} -> {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=ipapack.MODELS)
    ap.add_argument("--shard", type=int)
    ap.add_argument("--nshard", type=int)
    ap.add_argument("--merge", type=int, metavar="N")
    ap.add_argument("--sample", type=int, metavar="K")
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch

    rows, by = index(a.model)
    utts = list(by)
    if a.merge:
        parts = [
            torch.load(str(acts_path(a.model, i, a.merge)), weights_only=False)
            for i in range(a.merge)
        ]
        got = sorted(i for p in parts for i in p["ids"])
        if got != list(range(len(rows))):
            raise SystemExit("The shards do not cover the frame index.")
        finish(a.model, parts, rows, acts_path(a.model))
        return
    if a.sample:
        pick = np.linspace(0, len(utts) - 1, a.sample).round().astype(int)
        utts = [utts[i] for i in sorted(set(pick.tolist()))]
        dst = pathlib.Path(a.out) if a.out else acts_path(a.model)
    elif a.nshard:
        utts = utts[a.shard :: a.nshard]
        dst = acts_path(a.model, a.shard, a.nshard)
    else:
        dst = acts_path(a.model)
    if dst.exists():
        print(f"{dst} exists; delete it to re-read.")
        return
    part = read(a.model, utts, by, rows, a.device)
    if a.nshard and not a.sample:
        tmp = dst.with_name(dst.name + ".tmp")
        torch.save(part, str(tmp))
        os.replace(tmp, dst)
        print(f"-> {dst}")
    else:
        finish(a.model, [part], rows, dst)


if __name__ == "__main__":
    main()
