"""Scores every repair arm on SwitchLingua against each span decoded alone.

Usage:
  python experiments/4_wle/04_score_switchlingua.py --model xeus

Reads the span-alone (SEP) and unedited whole (TOG) decodes of
``experiments/1_interference`` and every arm under
``work/wle/switchlingua/<model>/``. The recordings are those with both a SEP
and a non-empty TOG decode. Per arm, the whole recording under the arm takes
TOG's place. Writes ``results/switchlingua_<model>.json``: ``none`` (no
intervention) and ``arms.<label>``, each with ``levels`` (mean r_min under the
arm) and ``compare`` (Δ = r_min(SEP) − r_min(arm), ``lenient``; Δ/r_SEP
``lenient_rel``; Δ_exact ``strict``; shared-phoneme Δ ``shared``), and
``one_window``, the recordings no longer than one window. ``compare`` also
holds ``specificity``: per recording, Δ_exact − shared Δ. ``contrasts.w<W>``
pairs WLE per recording with no intervention, the random subspace and the
sliding window at width W: ``<other>_minus_wle`` = Δ(other) − Δ(wle), positive
when WLE leaves less interference.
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
from phonint.data import switchlingua

_G = {}
WIDTHS = (1, 2, 3, 4)


def cells_of(its, spec, decodes):
    out = {}
    for k, sp in decodes.items():
        s = spec[its[k]["pair"]]
        c = interference.cell(
            [switchlingua.recording_tiers(its[k], sp, s)], list(s["unshared"])
        )
        if c is not None:
            out[k] = c
    return out


def block(label):
    """Levels and Δ of one condition (None: the unedited whole decode)."""
    its, spec, keys = _G["its"], _G["spec"], _G["keys"]
    if label is None:
        rows = {k: {"phones": _G["whole"][k]} for k in keys}
    else:
        rows = {r["key"]: r for r in paths.read_jsonl(_G["dir"] / label)}
    got = [k for k in keys if k in rows]
    tog = {k: switchlingua.tog_spans(its[k], rows[k]["phones"]) for k in got}
    cells = cells_of(its, spec, tog)
    sep = _G["sep"]
    ctl = interference.control_keys(sep, cells)
    out = {
        "levels": interference.levels(
            cells, shared_keys=interference.control_keys(cells)
        ),
        "compare": {
            **interference.compare(sep, cells),
            "specificity": stats.boot(
                [
                    (
                        k,
                        (sep[k]["strict"] - cells[k]["strict"])
                        - (sep[k]["shared"] - cells[k]["shared"]),
                    )
                    for k in ctl
                ]
            ),
        },
    }
    if label is not None and not label.startswith("oracle"):
        out["one_window"] = sorted(
            k for k in got if rows[k].get("windows") == 1
        )
    return out, {k: {"lenient": c["lenient"]} for k, c in cells.items()}


def contrasts(scores):
    """Per width, Δ(other) − Δ(wle) paired per recording (> 0: WLE lower)."""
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

    its = switchlingua.items()
    spec = switchlingua.unshared(its)
    d = paths.work("interference", "switchlingua", a.model, make=False)
    alone = {r["key"]: r["spans"] for r in paths.read_jsonl(d / "spans.jsonl")}
    whole = {r["key"]: r["phones"] for r in paths.read_jsonl(d / "whole.jsonl")}
    keys = sorted(k for k in its if k in alone and whole.get(k))
    arm_dir = paths.work("wle", "switchlingua", a.model)
    _G.update(
        its=its,
        spec=spec,
        keys=keys,
        whole=whole,
        dir=arm_dir,
        sep=cells_of(its, spec, {k: alone[k] for k in keys}),
    )
    files = sorted(f.name for f in arm_dir.glob("*.jsonl"))
    labels = [None, *files]
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(a.workers, len(labels)),
        mp_context=multiprocessing.get_context("fork"),
    ) as ex:
        blocks = list(ex.map(block, labels))
    names = ["none", *(f.removesuffix(".jsonl") for f in files)]
    scores = {n: b[1] for n, b in zip(names, blocks, strict=True)}
    tree = {
        "model": a.model,
        "none": blocks[0][0],
        "arms": {n: b[0] for n, b in zip(names[1:], blocks[1:], strict=True)},
        "contrasts": contrasts(scores),
    }
    out = stats.resolve(tree, a.workers)
    p = paths.write_json(
        paths.results("4_wle") / f"switchlingua_{a.model}.json", out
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
