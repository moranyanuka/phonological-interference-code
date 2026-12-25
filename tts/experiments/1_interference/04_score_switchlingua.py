"""Scores the TTS on SwitchLingua: each span alone (SEP) against the sentence.

Usage:
  python tts/experiments/1_interference/04_score_switchlingua.py

Reads ``work/tts/switchlingua/{lmspan,base}/spans.jsonl`` and writes
``results/switchlingua_tts.json``: ``levels.{sep,tog}`` (mean r_min with
intervals: ``lenient``, ``strict``, ``shared``, ``shared_base``, and the
outcome shares) and ``compare`` (Δ ``lenient``, Δ/r_SEP ``lenient_rel``,
Δ_exact ``strict``, shared-phoneme Δ ``shared`` and ``shared_rel``, and
``shared_base``, the shared drop with a same-base substitution kept). Each
recall is averaged over the four seeds before the worse span is taken.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    its = switch.items()
    spec = switch.unshared(its)
    sep = switch.cells("lmspan", its, spec)
    tog = switch.cells("base", its, spec)
    out = stats.resolve(
        {
            "model": "tts",
            "levels": {
                "sep": switch.levels(sep, tog),
                "tog": switch.levels(tog, sep),
            },
            "compare": switch.compare(sep, tog),
        },
        a.workers,
    )
    p = paths.write_json(
        tpaths.results("1_interference") / "switchlingua_tts.json", out
    )
    d = out["compare"]
    print(
        f"tts: Δ = {d['lenient']['value']:.3f}, "
        f"Δ/r_SEP = {d['lenient_rel']['value']:.3f}, "
        f"shared Δ = {d['shared']['value']:.3f} -> {p}"
    )


if __name__ == "__main__":
    main()
