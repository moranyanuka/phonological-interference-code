"""Scores the TTS repair arms on SwitchLingua against each span alone.

Usage:
  python tts/experiments/4_wle/04_score_switchlingua.py

Reads ``work/tts/switchlingua/<arm>/spans.jsonl`` for SEP (``lmspan``) and
every arm, and the window arms. chunk records (``tokens/*.jsonl``). Writes
``results/switchlingua_tts.json``:

  sep                 levels of each span alone.
  arms.<arm>          ``levels`` and ``compare`` (as in
                      ``1_interference/results/switchlingua_tts.json``).
  contrasts.<a>-<b>   paired per sentence, Δ(a) − Δ(b), lenient.
  reads_as.<arm>      share of edited chunks inside one language whose target
                      is nearest that language's centroid (blocks 14 and 22),
                      by whether the target's window lies inside one language.

Arms: ``base`` (one pass), ``chunks_span`` (span by span, no edit),
``chunks_fixed`` (12-phoneme chunks, no edit), ``wle_fixed`` (fixed window),
``wle_span`` (span window), ``oracle`` (the span language's centroid) and each
edit's random-subspace control (``<arm>_random``).
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tpaths
from phonint_tts import switch

from phonint import paths
from phonint import stats

ARMS = (
    "base",
    "chunks_span",
    "chunks_fixed",
    "wle_fixed",
    "wle_fixed_random",
    "wle_span",
    "wle_span_random",
    "oracle",
    "oracle_random",
)
CONTRASTS = (
    ("wle_span", "base"),
    ("wle_span", "wle_span_random"),
    ("wle_fixed", "base"),
    ("wle_fixed", "wle_fixed_random"),
    ("wle_fixed", "chunks_fixed"),
    ("oracle", "base"),
    ("oracle", "oracle_random"),
    ("wle_span", "oracle"),
    ("wle_fixed", "wle_span"),
    ("chunks_fixed", "base"),
)
READ_BLOCKS = ("14", "22")


def reads_as(arm, its):
    cnt = {b: {"pure": [0, 0], "straddling": [0, 0]} for b in READ_BLOCKS}
    for r in switch.read_renders(arm):
        for ch in r["chunks"]:
            if not ch.get("reads_as") or "+" in ch["lang"]:
                continue
            own = switch.label(ch["lang"])
            for b in READ_BLOCKS:
                c = cnt[b]["pure" if "+" not in ch["wlang"] else "straddling"]
                c[0] += ch["reads_as"][b] == own
                c[1] += 1
    return {
        b: {
            w: {"share": c[0] / c[1] if c[1] else None, "n_chunks": c[1]}
            for w, c in d.items()
        }
        for b, d in cnt.items()
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    its = switch.items()
    spec = switch.unshared(its)
    sep = switch.cells("lmspan", its, spec)
    cells = {arm: switch.cells(arm, its, spec) for arm in ARMS}
    window = [
        arm for arm in ("wle_fixed", "wle_span") if switch.read_renders(arm)
    ]
    out = stats.resolve(
        {
            "model": "tts",
            "sep": switch.levels(sep),
            "arms": {
                arm: {
                    "levels": switch.levels(c, sep),
                    "compare": switch.compare(sep, c),
                }
                for arm, c in cells.items()
            },
            "contrasts": {
                f"{x}-{y}": switch.contrast(sep, cells[x], cells[y])
                for x, y in CONTRASTS
            },
            "reads_as": {arm: reads_as(arm, its) for arm in window},
        },
        a.workers,
    )
    p = paths.write_json(tpaths.results("4_wle") / "switchlingua_tts.json", out)
    for arm in ARMS:
        d = out["arms"][arm]
        print(
            f"{arm:16s} r_TOG = {d['levels']['lenient']['value']:.3f}  "
            f"Δ = {d['compare']['lenient']['value']:.3f}"
        )
    print(f"-> {p}")


if __name__ == "__main__":
    main()
