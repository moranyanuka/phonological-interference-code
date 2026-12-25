"""Transcribes every two-language Spliced FLEURS clip under one repair arm.

Usage:
  python experiments/4_wle/03_decode_spliced.py --model xeus --arm wle

Arms and flags as in ``02_decode_switchlingua.py``. Only the TOG input of each
clip (its two halves joined) is decoded; SEP and SAME come from the unedited
decodes of ``experiments/1_interference``. Writes
``work/wle/spliced/<model>/<label>.json``: ``{<key>+<key>: phones}``.
``--limit N`` decodes N clips taken one per ordered pair in turn.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import models
from phonint import paths
from phonint import wle
from phonint.data import spliced_fleurs


def args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("xeus", "powsm"))
    ap.add_argument("--arm", required=True, choices=wle.ARMS)
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--languages", choices=sorted(wle.SUBSETS))
    ap.add_argument("--rank", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def tog_inputs(limit):
    """Returns ``[(whole key, (half, half))]``, round-robin over pairs."""
    cs = spliced_fleurs.clips()
    order = sorted(cs, key=lambda u: (u.rsplit("__", 1)[1], u))
    out = []
    for u in order[: limit or None]:
        (_, _, src), _ = spliced_fleurs.cell_inputs(cs[u], "tog")
        out.append((spliced_fleurs.whole_key(src), src))
    return out


def runs_of(hs, starts):
    """Each half's language class over its samples of the joined input."""
    sr = spliced_fleurs.SR
    ends = list(starts[1:]) + [starts[-1] + hs[-1]["hi"] - hs[-1]["lo"]]
    return [
        (lo / sr, hi / sr, wle.CLASS[h["lang"]])
        for h, lo, hi in zip(hs, starts, ends, strict=True)
    ]


def main():
    a = args()
    label = wle.arm_label(
        a.arm, a.width, a.languages, a.rank or wle.subspace.RANK
    )
    f = paths.work("wle", "spliced", a.model) / f"{label}.json"
    out = paths.read_json(f) if f.exists() else {}
    jobs = tog_inputs(a.limit)
    todo = [(k, hs) for k, hs in jobs if k not in out]
    print(
        f"{a.model} {label}: {len(todo)} of {len(jobs)} to decode", flush=True
    )
    if not todo:
        return
    mod = models.get(a.model)
    m = mod.load(a.device)
    sr = spliced_fleurs.SR
    with wle.Condition(mod, m, a.arm, a.width, a.languages, a.rank) as cond:
        for n, (k, hs) in enumerate(todo, 1):
            y, starts = spliced_fleurs.input_audio(hs)
            out[k] = cond.transcribe(y, sr, runs_of(hs, starts))
            if n % 50 == 0 or n == len(todo):
                paths.write_json(f, out)
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
