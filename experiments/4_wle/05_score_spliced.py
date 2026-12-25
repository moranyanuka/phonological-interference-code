"""Scores every repair arm on Spliced FLEURS against the same-language splice.

Usage:
  python experiments/4_wle/05_score_spliced.py --model xeus

Reads the unedited decodes of ``experiments/1_interference``
(``work/interference/spliced/<model>/decodes.json``) and every arm under
``work/wle/spliced/<model>/``. Per arm, TOG is read off the arm's decode and
SEP and SAME stay unedited, so Δ(arm) = r_min(SAME) − r_min(TOG under the arm).
The clips are those with r_min in all three cells. Writes
``results/spliced_<model>.json``: ``none`` and ``arms.<label>``, each with
``n_scored``, ``levels`` (TOG) and ``compare`` (``lenient`` Δ,
``lenient_rel``, ``strict``, ``shared``, ``shared_rel``, and ``specificity``,
per clip Δ_exact − shared Δ) and ``contrasts.w<W>``: TOG under WLE paired per
clip with no intervention, the random subspace and the sliding window at width
W, ``<other>_minus_wle`` = Δ(other) − Δ(wle), positive when WLE leaves less
interference (clips with r_min under SAME and both TOGs).
"""

import argparse
import concurrent.futures
import multiprocessing
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import interference
from phonint import paths
from phonint import stats
from phonint.data import spliced_fleurs

_G = {}
WIDTHS = (1, 2, 3, 4)


def cells(store):
    """``{cell: {clip: interference.cell}}`` for one decode store."""
    cs, spec = _G["clips"], _G["spec"]
    out = {cell: {} for cell in spliced_fleurs.CELLS}
    for uid, c in sorted(cs.items()):
        s = spec[spliced_fleurs.pair_key(c["lang_a"], c["lang_b"])]
        for cell in spliced_fleurs.CELLS:
            spans = [
                (h["lang"], h["phones"], hyp)
                for _, h, hyp in spliced_fleurs.transcripts(store, c, cell)
            ]
            rt = interference.recording_tiers(spans, s)
            out[cell][uid] = interference.cell([rt], list(s["unshared"]))
    return out


def block(label):
    base = _G["base"]
    if label is None:
        store = base
    else:
        arm = _G["arms"][label]
        whole = dict(base["whole"])
        for k in _G["tog_keys"]:
            whole[k] = arm.get(k)
        store = {"alone": base["alone"], "whole": whole}
    cc = cells(store)
    both = sorted(
        set.intersection(
            *(
                {k for k, c in x.items() if c and c["lenient"] is not None}
                for x in cc.values()
            )
        )
    )
    sub = {n: {k: x[k] for k in both} for n, x in cc.items()}
    ctl = set(interference.control_keys(*sub.values()))
    ctl = [k for k in _G["clips"] if k in ctl]
    a, b = sub["same"], sub["tog"]
    levels = interference.levels(b)
    levels["shared"] = stats.boot([(k, b[k]["shared"]) for k in ctl])
    return {
        "n_scored": len(both),
        "levels": levels,
        "compare": {
            "lenient": stats.boot(interference.drop(a, b, "lenient")),
            "lenient_rel": stats.boot_rel(
                interference.drop_rel(a, b, "lenient")
            ),
            "strict": stats.boot(interference.drop(a, b, "strict")),
            "shared": stats.boot(
                [(k, a[k]["shared"] - b[k]["shared"]) for k in ctl]
            ),
            "shared_rel": stats.boot_rel(
                [
                    (k, a[k]["shared"] - b[k]["shared"], a[k]["shared"])
                    for k in ctl
                ]
            ),
            "specificity": stats.boot(
                [
                    (
                        k,
                        (a[k]["strict"] - b[k]["strict"])
                        - (a[k]["shared"] - b[k]["shared"]),
                    )
                    for k in ctl
                ]
            ),
        },
    }, {
        k: {"lenient": cc["tog"][k]["lenient"]}
        for k in cc["tog"]
        if all(
            cc[n].get(k) and cc[n][k]["lenient"] is not None
            for n in ("tog", "same")
        )
    }


def contrasts(scores):
    """Per width, Δ(other) − Δ(wle) paired per clip (> 0: WLE lower)."""
    out = {}
    for w in WIDTHS:
        wle = scores.get(f"wle_w{w}")
        if wle is None:
            continue
        others = {
            "none": scores["none"],
            "random": scores.get(f"random_w{w}"),
            "window": scores.get(f"window_w{w}"),
        }
        out[f"w{w}"] = {
            f"{name}_minus_wle": stats.boot(
                interference.drop(wle, other, "lenient")
            )
            for name, other in others.items()
            if other is not None
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("xeus", "powsm"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    cs = spliced_fleurs.clips()
    arms = {
        f.stem: paths.read_json(f)
        for f in sorted(paths.work("wle", "spliced", a.model).glob("*.json"))
    }
    tog = [spliced_fleurs.cell_inputs(c, "tog")[0][2] for c in cs.values()]
    _G.update(
        clips=cs,
        spec=spliced_fleurs.unshared(cs),
        base=spliced_fleurs.decodes(a.model),
        arms=arms,
        tog_keys=[spliced_fleurs.whole_key(src) for src in tog],
    )
    labels = [None, *arms]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(a.workers, len(labels)),
        mp_context=multiprocessing.get_context("fork"),
    ) as ex:
        blocks = list(ex.map(block, labels))
    scores = {n: b[1] for n, b in zip(["none", *arms], blocks, strict=True)}
    tree = {
        "model": a.model,
        "none": blocks[0][0],
        "arms": {n: b[0] for n, b in zip(arms, blocks[1:], strict=True)},
        "contrasts": contrasts(scores),
    }
    out = stats.resolve(tree, a.workers)
    p = paths.write_json(
        paths.results("4_wle") / f"spliced_{a.model}.json", out
    )
    for label, b in [("none", out["none"]), *out["arms"].items()]:
        c = b["compare"]["lenient"]
        print(
            f"{label:24s} Δ = {c['value']:.3f} "
            f"[{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] n = {c['n']}"
        )
    print(f"-> {p}")


if __name__ == "__main__":
    main()
