"""Scores a recognizer's SwitchLingua decodes, SEP against TOG.

Usage:
  python experiments/1_interference/03_score_switchlingua.py --model xeus

Reads ``work/interference/switchlingua/<model>/{spans,whole}.jsonl`` and writes
``results/switchlingua_<model>.json``: ``levels.{sep,tog}`` (mean r_min and the
outcome shares) and ``compare`` (Δ ``lenient``, Δ/r_SEP ``lenient_rel``,
Δ_exact ``strict``, shared-phoneme Δ ``shared``). A recording whose whole
transcript is missing or empty is left out of both conditions.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import interference
from phonint import paths
from phonint import stats
from phonint.data import switchlingua

MODELS = ("xeus", "powsm", "powsm_att", "powsm_atttag")


def conditions(model, its):
    d = paths.work("interference", "switchlingua", model, make=False)
    alone = {r["key"]: r["spans"] for r in paths.read_jsonl(d / "spans.jsonl")}
    whole = {
        r["key"]: r.get("by_lang", r.get("phones"))
        for r in paths.read_jsonl(d / "whole.jsonl")
    }
    sep, tog = {}, {}
    for k in sorted(its):
        w = whole.get(k)
        if (
            k not in alone
            or not w
            or (isinstance(w, dict) and not all(w.values()))
        ):
            continue
        sep[k], tog[k] = alone[k], switchlingua.tog_spans(its[k], w)
    return sep, tog


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    its = switchlingua.items()
    spec = switchlingua.unshared(its)
    cells = {}
    for name, cond in zip(
        ("sep", "tog"), conditions(a.model, its), strict=True
    ):
        cells[name] = {}
        for k, sp in cond.items():
            s = spec[its[k]["pair"]]
            c = interference.cell(
                [switchlingua.recording_tiers(its[k], sp, s)],
                list(s["unshared"]),
            )
            if c is not None:
                cells[name][k] = c
    out = stats.resolve(
        {
            "model": a.model,
            "levels": {
                n: interference.levels(
                    c, shared_keys=interference.control_keys(c)
                )
                for n, c in cells.items()
            },
            "compare": interference.compare(cells["sep"], cells["tog"]),
        },
        a.workers,
    )
    p = paths.write_json(
        paths.results("1_interference") / f"switchlingua_{a.model}.json", out
    )
    d = out["compare"]
    print(
        f"{a.model}: Δ = {d['lenient']['value']:.3f}, "
        f"Δ/r_SEP = {d['lenient_rel']['value']:.3f}, "
        f"shared Δ = {d['shared']['value']:.3f} -> {p}"
    )


if __name__ == "__main__":
    main()
