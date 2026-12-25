"""Collects the repair results into the paper's tables.

Usage:
  python experiments/4_wle/06_tables.py

Reads ``results/{switchlingua,spliced}_<model>.json`` and writes
``results/tables.json``:

  arms.<set>.<model>.<label>   Δ [95% CI] (lower is better), r_min under the
                               arm, Δ over the reference level (``rel``), the
                               share of Δ removed, (Δ_none − Δ_arm) / Δ_none,
                               and the share of the window's reduction at the
                               same width, (Δ_none − Δ_arm) / (Δ_none −
                               Δ_window).
  repair     tab:repair and tab:repair-detail (recognizer rows, SwitchLingua).
  oracle     tab:oracle.
  width      tab:width.
  subsets    tab:langset: the share per basis, as a range over a group.
  contrasts  per set and model, Δ(other) − Δ(wle) paired per recording or
             clip at each width (> 0: WLE leaves less interference).
  specificity  per set, model and condition, Δ_exact − shared Δ per
             recording or clip (0: unshared and shared phonemes fall alike).

On SwitchLingua Δ = r_min(SEP) − r_min(arm) over recordings; on Spliced FLEURS
Δ = r_min(SAME) − r_min(TOG under the arm) over clips.
"""

import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import wle

MODELS = ("xeus", "powsm")
SETS = {"switchlingua": "switchlingua", "spliced": "spliced"}
WIDTHS = (1, 2, 3, 4)
CODES = ("de", "es", "fr", "hi", "it", "ko")
GROUPS = {
    "all16": ["wle_w2"],
    "cs7": ["wle-cs7_w2"],
    "ie8": ["wle-ie8_w2"],
    "minus_one": [f"wle-minus_{c}_w2" for c in CODES],
    "minus_both": [f"wle-minus_en_{c}_w2" for c in CODES],
    "nonie8": ["wle-nonie8_w2"],
    "other9": ["wle-other9_w2"],
    "random": ["random-r6_w2", "random-r7_w2", "random-r8_w2"]
    + ["random-r12_w2", "random-r13_w2", "random-r14_w2", "random_w2"],
}


def width_of(label):
    m = re.search(r"_w(\d+)$", label)
    return int(m.group(1)) if m else 2


def rows(res):
    """Per condition: Δ, its interval, r_min under it and the share."""
    blocks = {"none": res["none"], **res["arms"]}
    none = res["none"]["compare"]["lenient"]["value"]
    out = {}
    for label, b in blocks.items():
        c, rel = b["compare"]["lenient"], b["compare"]["lenient_rel"]
        out[label] = {
            "delta": c["value"],
            "ci": c["ci"],
            "n": c["n"],
            "r_min": b["levels"]["lenient"]["value"],
            "rel": rel["value"],
            "rel_ci": rel["ci"],
        }
    for label, r in out.items():
        r["removed"] = (none - r["delta"]) / none
        win = out.get(f"window_w{width_of(label)}")
        if label == "none" or win is None or win["delta"] == none:
            r["share"] = None
        else:
            r["share"] = (none - r["delta"]) / (none - win["delta"])
    return out


def pick(arms, labels, keys=("delta", "ci", "r_min")):
    return {lb: {k: arms[lb][k] for k in keys} for lb in labels if lb in arms}


def main():
    res = {
        s: {
            m: paths.read_json(paths.results("4_wle") / f"{s}_{m}.json")
            for m in MODELS
            if (paths.results("4_wle") / f"{s}_{m}.json").exists()
        }
        for s in SETS
    }
    arms = {s: {m: rows(r) for m, r in res[s].items()} for s in SETS}
    sl = arms["switchlingua"]
    main_rows = ["none", "window_w2", "wle_w2", "random_w2"]
    oracle_rows = [*main_rows, "oracle", "oracle_random"]
    width_rows = [
        f"{a}_w{w}" for a in ("window", "wle", "random") for w in WIDTHS
    ]
    out = {
        "arms": arms,
        "repair": {
            m: pick(
                a, [*main_rows, "oracle"], ("delta", "ci", "r_min", "removed")
            )
            for m, a in sl.items()
        },
        "oracle": {
            s: {m: pick(a, oracle_rows) for m, a in arms[s].items()}
            for s in SETS
        },
        "width": {
            s: {
                m: pick(a, ["none", *width_rows], ("delta", "ci", "share"))
                for m, a in arms[s].items()
            }
            for s in SETS
        },
        "subsets": {
            s: {
                m: {
                    g: [
                        min(a[lb]["share"] for lb in labels),
                        max(a[lb]["share"] for lb in labels),
                    ]
                    for g, labels in GROUPS.items()
                    if all(lb in a for lb in labels)
                }
                for m, a in arms[s].items()
            }
            for s in SETS
        },
        "subset_languages": wle.SUBSETS,
        "contrasts": {
            s: {m: r["contrasts"] for m, r in res[s].items()} for s in SETS
        },
        "specificity": {
            s: {
                m: {
                    lb: b["compare"]["specificity"]
                    for lb, b in [("none", r["none"]), *r["arms"].items()]
                    if lb in oracle_rows
                }
                for m, r in res[s].items()
            }
            for s in SETS
        },
    }
    p = paths.write_json(paths.results("4_wle") / "tables.json", out)
    for s in SETS:
        for m, a in arms[s].items():
            print(f"\n{s}, {m}")
            for lb in [*oracle_rows, *width_rows]:
                if lb in a:
                    r = a[lb]
                    sh = (
                        "" if r["share"] is None else f" share {r['share']:.2f}"
                    )
                    print(
                        f"  {lb:16s} {r['delta']:.3f} "
                        f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]{sh}"
                    )
            for g, (lo, hi) in out["subsets"][s][m].items():
                print(f"  basis {g:12s} share {lo:.2f} to {hi:.2f}")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
