"""Scores the probe's SEP/TOG drop on SwitchLingua (fig:probedelta).

Usage:
  python experiments/2_probe/05_score_switchlingua.py --model powsm

Unit: one encoder frame inside a span's inset whose centre lies in a word,
present in the TOG read, the SEP read and the unpadded span (whose encode
drops the last frame). ``p_own_sep`` / ``p_own_tog`` is the probe's mean
probability on the frame's own language (chance 1/16) with the span alone
(padded with its own audio) and inside the whole recording; ``delta`` is
their per-frame difference (positive: the other language lowers the
estimate). Intervals are cluster bootstraps over recordings (``ci_item``)
and over SwitchLingua conversations (``ci_conversation``), 4,000 draws.

Writes ``experiments/2_probe/results/switchlingua_<model>.json``.
"""

import argparse
import importlib
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import models
from phonint import paths
from phonint import stats
from phonint.data import switchlingua

SECTION = "2_probe"
N_BOOT = 4000
READ = importlib.import_module("04_read_switchlingua")
TIMES = paths.METADATA / "switchlingua_v2_word_times.json"


def conversation(uid):
    return "_".join(uid.split("_")[:2])


def cell(uids, convs, vals):
    pt, lo, hi = stats.boot_ci_fast(uids, vals, n=N_BOOT)
    _, clo, chi = stats.boot_ci_fast(convs, vals, n=N_BOOT)
    return {
        "value": pt,
        "ci_item": [lo, hi],
        "ci_conversation": [clo, chi],
    }


def frames(model):
    """Returns per-frame ``(uid, p_own_sep, p_own_tog)`` arrays."""
    items = switchlingua.items()
    times = paths.read_json(TIMES)["items"]
    reads = {r["uid"]: r for r in paths.read_jsonl(READ.reads_path(model))}
    if set(reads) != set(items):
        raise SystemExit(f"{len(set(items) - set(reads))} recordings unread.")
    uid, sep, tog = [], [], []
    n_spans = 0
    for k in sorted(items):
        e, r = items[k], reads[k]
        fs, n_whole = r["frame_sec"], r["n_whole"]
        centres = (np.arange(n_whole) + 0.5) * fs
        lab = np.full(n_whole, None, dtype=object)
        for w, (t0, t1) in zip(e["words"], times[k], strict=True):
            lab[(centres >= t0) & (centres < t1)] = READ.CLASS[w["lang"]]
        pair = r["pair_classes"]
        for s in r["spans"]:
            if not s["scored"]:
                continue
            n_spans += 1
            own = READ.CLASS[e["runs"][s["i"]][2]]
            oi = pair.index(own)
            a, b = s["a"], s["b"]
            n = min(s["n_alone"], len(s["sep_p"]), b - a, n_whole - a)
            for i in range(n):
                j = a + i
                if lab[j] is None:
                    continue
                if lab[j] != own:
                    raise SystemExit(f"{k} frame {j}: {lab[j]} in a {own} span")
                uid.append(k)
                sep.append(s["sep_p"][i][oi])
                tog.append(r["tog_p"][j][oi])
    return np.array(uid), np.array(sep), np.array(tog), n_spans


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=models.NAMES)
    a = ap.parse_args()

    uid, sep, tog, n_spans = frames(a.model)
    conv = np.array([conversation(u) for u in uid])
    out = {
        "model": a.model,
        "layer": paths.read_jsonl(READ.reads_path(a.model))[0]["layer"],
        "n_frames": int(len(uid)),
        "n_spans": n_spans,
        "n_recordings": int(len(set(uid.tolist()))),
        "n_conversations": int(len(set(conv.tolist()))),
        "p_own_sep": cell(uid, conv, sep),
        "p_own_tog": cell(uid, conv, tog),
        "delta": cell(uid, conv, sep - tog),
    }
    dst = paths.results(SECTION) / f"switchlingua_{a.model}.json"
    paths.write_json(dst, out)
    d = out["delta"]
    print(
        f"{a.model}: SEP {out['p_own_sep']['value']:.3f} TOG "
        f"{out['p_own_tog']['value']:.3f} delta {d['value']:+.3f} "
        f"{d['ci_item']} ({out['n_frames']} frames)"
    )
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
