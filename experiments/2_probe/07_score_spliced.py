"""Scores the probe's SEP/TOG drop on Spliced FLEURS (fig:probedelta).

Usage:
  python experiments/2_probe/07_score_spliced.py --model powsm

Unit: one scored half. Its value in a cell is the probe's mean probability on
the half's own language over its word frames (chance 1/16). SEP is the half
beside another voice of its own language, TOG the half beside the other
language; ``delta`` is the per-half SEP - TOG, averaged over the 600 halves.
Intervals: ``ci_clip`` resamples clips; ``ci_voice`` resamples voices, each
half weighted by every voice its value depends on (4,000 draws).

Writes ``experiments/2_probe/results/spliced_<model>.json``.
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
from phonint.data import spliced_fleurs

SECTION = "2_probe"
N_BOOT = 4000
READ = importlib.import_module("06_read_spliced")


def voice(h):
    """A half's voice cluster, named by the probe's class of its language."""
    lang, n = h["voice"].split(":")
    return f"{READ.CLASS[lang]}:{n}"


def ci(rows):
    v = np.array([r["value"] for r in rows], dtype=float)
    pt, lo, hi = stats.boot_ci_fast([r["clip"] for r in rows], v, n=N_BOOT)
    _, vlo, vhi = stats.boot_voice(
        [(tuple(r["voices"]), r["value"]) for r in rows], n=N_BOOT
    )
    return {"value": pt, "ci_clip": [lo, hi], "ci_voice": [vlo, vhi]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=models.NAMES)
    a = ap.parse_args()

    clips = spliced_fleurs.clips()
    reads = {r["uid"]: r for r in paths.read_jsonl(READ.reads_path(a.model))}
    if set(reads) != set(clips):
        raise SystemExit(f"{len(set(clips) - set(reads))} clips unread.")
    halves = []
    for k in clips:
        c, r = clips[k], reads[k]
        h = c["halves"]
        for side, own in (("a", 0), ("b", 1)):
            other, partner = ("b", "pa") if side == "a" else ("a", "pb")
            row = {"clip": k}
            for cell, mate in (("same", partner), ("tog", other)):
                x = r["cells"][f"{cell}_{side}"]
                p = np.asarray(x["p"], dtype=np.float16).astype(np.float32)
                w = np.asarray(x["word"], dtype=bool)
                if not w.any():
                    raise SystemExit(f"{k} {cell}_{side}: no word frame")
                row[cell] = float(p[w, own].mean())
                row[f"voices_{cell}"] = [voice(h[side]), voice(h[mate])]
            halves.append(row)

    def rows(fn, vs):
        return [
            {"clip": x["clip"], "voices": vs(x), "value": fn(x)} for x in halves
        ]

    out = {
        "model": a.model,
        "layer": next(iter(reads.values()))["layer"],
        "n_halves": len(halves),
        "n_clips": len(clips),
        "p_own_sep": ci(rows(lambda x: x["same"], lambda x: x["voices_same"])),
        "p_own_tog": ci(rows(lambda x: x["tog"], lambda x: x["voices_tog"])),
        "delta": ci(
            rows(
                lambda x: x["same"] - x["tog"],
                lambda x: sorted(set(x["voices_same"]) | set(x["voices_tog"])),
            )
        ),
    }
    dst = paths.results(SECTION) / f"spliced_{a.model}.json"
    paths.write_json(dst, out)
    d = out["delta"]
    print(
        f"{a.model}: SEP {out['p_own_sep']['value']:.3f} TOG "
        f"{out['p_own_tog']['value']:.3f} delta {d['value']:+.3f} "
        f"voice {d['ci_voice']}"
    )
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
