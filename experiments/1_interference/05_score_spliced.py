"""Scores a recognizer's Spliced FLEURS decodes in the three cells.

Usage:
  python experiments/1_interference/05_score_spliced.py --model xeus

Reads ``work/interference/spliced/<model>/decodes.json``. A half in a joined
input is read off the whole transcript by alignment, as on SwitchLingua; an
empty or failed whole-input decode makes its clip unmeasurable. Levels and
contrasts are reported on the clips with r_min in all three cells (the shared
tier on those with a shared r_min too, resampled in cut-table clip order).
Writes ``results/spliced_<model>.json``:

  levels.<sep|same|tog>   mean r_min (``lenient``, ``strict``, ``shared``) and
                          the outcome shares.
  compare.same_to_tog     the paper's Δ on this set: ``lenient`` (Δ),
                          ``lenient_rel`` (Δ / r_min(same)), ``strict``
                          (Δ_exact), ``shared`` and ``shared_rel`` (the shared
                          tier), ``specificity`` (per clip, Δ_exact − shared Δ).
  compare.sep_to_tog      the same from each half alone.
  compare.sep_to_same     what a same-language neighbour costs.
  unshared                the unshared phonemes of each pair with their counts.
  per_clip                each clip's lenient recall per half and r_min.
"""

import argparse
import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import interference
from phonint import paths
from phonint import recall
from phonint import stats
from phonint.data import spliced_fleurs

MODELS = ("xeus", "powsm", "powsm_att", "powsm_atttag")
CONTRASTS = (
    ("same_to_tog", "same", "tog"),
    ("sep_to_tog", "sep", "tog"),
    ("sep_to_same", "sep", "same"),
)


def clip_cells(store, cs, spec):
    """Returns ``{cell: {clip: interference.cell}}``."""
    cells = {cell: {} for cell in spliced_fleurs.CELLS}
    for uid, c in sorted(cs.items()):
        s = spec[spliced_fleurs.pair_key(c["lang_a"], c["lang_b"])]
        for cell in spliced_fleurs.CELLS:
            spans = [
                (h["lang"], h["phones"], hyp)
                for _, h, hyp in spliced_fleurs.transcripts(store, c, cell)
            ]
            rt = interference.recording_tiers(spans, s)
            cells[cell][uid] = interference.cell([rt], list(s["unshared"]))
    return cells


def contrast(a, b, ctl):
    """Δ from cell ``a`` to cell ``b``; ``ctl`` lists the shared-tier clips."""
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
    }


def per_clip(sub, langs_of):
    return {
        k: {
            cell: {
                "joint": sub[cell][k]["lenient"],
                "recall": {
                    side: sub[cell][k]["recall"]["lenient"][lang]
                    for side, lang in zip(
                        spliced_fleurs.SIDES, langs_of[k], strict=True
                    )
                },
            }
            for cell in spliced_fleurs.CELLS
        }
        for k in sorted(sub["sep"])
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    cs = spliced_fleurs.clips()
    recall.check_minor_marks(
        collections.Counter(
            p for h in spliced_fleurs.halves().values() for p in h["phones"]
        )
    )
    spec = spliced_fleurs.unshared(cs)
    store = spliced_fleurs.decodes(a.model)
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
    out = stats.resolve(
        {
            "model": a.model,
            "n_clips": len(cs),
            "n_scored": len(both),
            "empty_whole_decodes": spliced_fleurs.empty_decodes(store, cs),
            "levels": levels,
            "compare": {
                name: contrast(sub[c1], sub[c2], ctl)
                for name, c1, c2 in CONTRASTS
            },
            "unshared": {
                pk: {
                    lg: dict(sorted(n.items())) for lg, n in s["counts"].items()
                }
                for pk, s in spec.items()
            },
            "per_clip": per_clip(
                sub, {k: (cs[k]["lang_a"], cs[k]["lang_b"]) for k in both}
            ),
        },
        a.workers,
    )
    p = paths.write_json(
        paths.results("1_interference") / f"spliced_{a.model}.json", out
    )
    d = out["compare"]["same_to_tog"]
    print(
        f"{a.model}: {len(both)} clips, Δ = {d['lenient']['value']:.3f}, "
        f"Δ/r = {d['lenient_rel']['value']:.3f}, "
        f"shared Δ = {d['shared']['value']:.3f} -> {p}"
    )


if __name__ == "__main__":
    main()
