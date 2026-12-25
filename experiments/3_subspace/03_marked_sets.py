"""Builds the unshared (marked) phoneme sets of every ordered language pair.

Usage:
  python experiments/3_subspace/03_marked_sets.py

A phoneme of A is unshared with B when A's training references use it at least
three times and B's never do, after `phonint.steer.fold`. Writes
``work/subspace/marked_sets.json`` (``counts``, ``inv`` per language,
``marked`` per pair ``A>B``) and ``marked_sets_notation.json``, the same over
base letters (`phonint.steer.notation_tokens`). Only training references are
read.
"""

import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import steer
from phonint.data import ipapack


def build(rows, tok):
    counts = {lang: collections.Counter() for lang in steer.LANGS}
    for r in rows:
        for p in tok(steer.refs(r)):
            counts[r["lang"]][steer.fold(p)] += 1
    marked = {
        steer.pair(a, b): sorted(steer.marked_from_counts(counts, a, b))
        for a, b in steer.ordered_pairs()
    }
    return {
        "reading": None,
        "min_host": steer.MIN_HOST,
        "counts": {k: dict(sorted(v.items())) for k, v in counts.items()},
        "inv": {k: sorted(v) for k, v in counts.items()},
        "marked": marked,
        "empty_pairs": sorted(k for k, v in marked.items() if not v),
    }


def main():
    train = ipapack.rows(split="train")
    for reading, tok in (
        ("main", lambda x: x),
        ("notation", steer.notation_tokens),
    ):
        out = build(train, tok)
        out["reading"] = reading
        paths.write_json(steer.marked_path(reading), out)
        sizes = sorted(len(v) for v in out["marked"].values())
        print(
            f"{reading}: {len(sizes)} pairs, median "
            f"{sizes[len(sizes) // 2]} unshared phonemes, empty "
            f"{out['empty_pairs']}"
        )


if __name__ == "__main__":
    main()
