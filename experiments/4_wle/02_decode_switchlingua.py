"""Transcribes every SwitchLingua recording whole under one repair arm.

Usage:
  python experiments/4_wle/02_decode_switchlingua.py --model xeus --arm wle
  python experiments/4_wle/02_decode_switchlingua.py --model powsm \
      --arm wle --languages cs7

Arms: ``wle`` (WLE through the language subspace), ``window`` (the sliding
window), ``random`` (WLE through a random subspace of the same rank),
``oracle`` (each frame set to the centroid of its known language) and
``oracle_random``. ``--width`` sets the window, ``--languages`` a basis fitted
on a language subset (``01_fit_subsets.py``), ``--rank`` the random control's
rank. POWSM is its CTC head.

Writes ``work/wle/switchlingua/<model>/<label>.jsonl`` with one row per
recording: the whole transcript and the number of windows.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import audio
from phonint import models
from phonint import paths
from phonint import wle
from phonint.data import switchlingua


def args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("xeus", "powsm"))
    ap.add_argument("--arm", required=True, choices=wle.ARMS)
    ap.add_argument("--width", type=float, default=2.0)
    ap.add_argument("--languages", choices=sorted(wle.SUBSETS))
    ap.add_argument("--rank", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--subset", type=int, default=0, help="N evenly spaced recordings"
    )
    ap.add_argument("--keys", help="comma-separated recordings")
    return ap.parse_args()


def runs_of(e):
    return sorted((t0, t1, wle.CLASS[lg]) for t0, t1, lg in e["runs"])


def main():
    a = args()
    label = wle.arm_label(
        a.arm, a.width, a.languages, a.rank or wle.subspace.RANK
    )
    out = paths.work("wle", "switchlingua", a.model) / f"{label}.jsonl"
    done = {r["key"]: r for r in paths.read_jsonl(out)} if out.exists() else {}
    its = switchlingua.items()
    keys = sorted(its)
    if a.subset:
        keys = keys[:: max(1, len(keys) // a.subset)][: a.subset]
    if a.keys:
        keys = sorted(set(keys) | set(a.keys.split(",")))
    todo = [k for k in keys if k not in done]
    print(
        f"{a.model} {label}: {len(todo)} of {len(keys)} to decode", flush=True
    )
    if not todo:
        return
    mod = models.get(a.model)
    m = mod.load(a.device)
    with wle.Condition(mod, m, a.arm, a.width, a.languages, a.rank) as cond:
        for n, k in enumerate(todo, 1):
            e = its[k]
            y, sr = audio.load(
                switchlingua.source_path(e), pcm16=a.model == "xeus"
            )
            done[k] = {
                "key": k,
                "phones": cond.transcribe(y, sr, runs_of(e)),
                "windows": cond.n_windows(y, sr),
            }
            if n % 20 == 0 or n == len(todo):
                paths.write_jsonl(out, [done[x] for x in sorted(done)])
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
