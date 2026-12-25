"""Scores the TTS on Spliced FLEURS in the three cells.

Usage:
  python tts/experiments/1_interference/08_score_spliced.py

Reads ``work/tts/spliced/transcripts.jsonl`` (``{name, phones}``), ``name``
``sep__<half>_s<seed>`` for a
half generated alone, ``two__<h1>+<h2>_s<seed>__<i>`` for half i of a
two-half generation cut at the boundary (absent when the cut failed). Each
recall is averaged over the four seeds before the worse half is taken. Levels
and contrasts are on the clips with r_min in all three cells. Writes
``results/spliced_tts.json`` with the keys of the recognizers'
``spliced_<model>.json``: ``levels.<sep|same|tog>``, ``compare.same_to_tog``
(the paper's Δ on this set), ``compare.sep_to_tog`` and
``compare.sep_to_same``, ``per_clip``.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tpaths

from phonint import interference
from phonint import paths
from phonint import stats
from phonint.data import spliced_fleurs

CONTRASTS = (
    ("same_to_tog", "same", "tog"),
    ("sep_to_tog", "sep", "tog"),
    ("sep_to_same", "sep", "same"),
)
SEEDS = (0, 1, 2, 3)


def render_key(h, src, seed):
    """The transcript key of half ``h`` in one generation."""
    if src is None:
        return f"sep__{h['key']}_s{seed}"
    i = [x["key"] for x in src].index(h["key"])
    return f"two__{spliced_fleurs.whole_key(src)}_s{seed}__{i}"


def clip_cells(store, cs, spec):
    cells = {cell: {} for cell in spliced_fleurs.CELLS}
    for uid, c in sorted(cs.items()):
        s = spec[spliced_fleurs.pair_key(c["lang_a"], c["lang_b"])]
        for cell in spliced_fleurs.CELLS:
            reps = []
            for seed in SEEDS:
                spans = [
                    (
                        h["lang"],
                        h["phones"],
                        store.get(render_key(h, src, seed)),
                    )
                    for _, h, src in spliced_fleurs.cell_inputs(c, cell)
                ]
                reps.append(interference.recording_tiers(spans, s))
            cells[cell][uid] = interference.cell(reps, list(s["unshared"]))
    return cells


def contrast(a, b, ctl):
    return {
        "lenient": stats.boot(interference.drop(a, b, "lenient")),
        "lenient_rel": stats.boot_rel(interference.drop_rel(a, b, "lenient")),
        "strict": stats.boot(interference.drop(a, b, "strict")),
        "shared": stats.boot(
            [(k, a[k]["shared"] - b[k]["shared"]) for k in ctl]
        ),
        "shared_rel": stats.boot_rel(
            [(k, a[k]["shared"] - b[k]["shared"], a[k]["shared"]) for k in ctl]
        ),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    cs = spliced_fleurs.clips()
    spec = spliced_fleurs.unshared(cs)
    store = {
        r["name"]: r["phones"]
        for r in paths.read_jsonl(
            tpaths.work("spliced", make=False) / "transcripts.jsonl"
        )
    }
    cells = clip_cells(store, cs, spec)
    both = sorted(
        set.intersection(
            *(
                {k for k, c in cc.items() if c and c["lenient"] is not None}
                for cc in cells.values()
            )
        )
    )
    sub = {n: {k: cc[k] for k in both} for n, cc in cells.items()}
    ctl = set(interference.control_keys(*sub.values()))
    ctl = [k for k in cs if k in ctl]
    levels = {}
    for n, c in sub.items():
        levels[n] = interference.levels(c)
        levels[n]["shared"] = stats.boot([(k, c[k]["shared"]) for k in ctl])
    langs = {k: (cs[k]["lang_a"], cs[k]["lang_b"]) for k in both}
    out = stats.resolve(
        {
            "model": "tts",
            "n_clips": len(cs),
            "n_scored": len(both),
            "levels": levels,
            "compare": {
                name: contrast(sub[c1], sub[c2], ctl)
                for name, c1, c2 in CONTRASTS
            },
            "per_clip": {
                k: {
                    cell: {
                        "joint": sub[cell][k]["lenient"],
                        "recall": {
                            side: sub[cell][k]["recall"]["lenient"][lg]
                            for side, lg in zip(
                                spliced_fleurs.SIDES, langs[k], strict=True
                            )
                        },
                    }
                    for cell in spliced_fleurs.CELLS
                }
                for k in both
            },
        },
        a.workers,
    )
    p = paths.write_json(
        tpaths.results("1_interference") / "spliced_tts.json", out
    )
    d = out["compare"]["same_to_tog"]
    print(
        f"tts: {len(both)} clips, Δ = {d['lenient']['value']:.3f}, "
        f"Δ/r = {d['lenient_rel']['value']:.3f}, "
        f"shared Δ = {d['shared']['value']:.3f} -> {p}"
    )


if __name__ == "__main__":
    main()
