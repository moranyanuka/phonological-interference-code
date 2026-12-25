"""Builds the held-out item set: two speaker tiers, a target B and a third C.

Usage:
  python experiments/3_subspace/04_items.py

Every one of the probe's 5,800 test utterances becomes an item. Speaker groups
(``boot_key``: the speaker, or a voice cluster on FLEURS) are split between a
development tier (``select``), on which the start block is chosen, and a test
tier (``report``), on which every reported number is read. Within each tier
and language the utterances are put in a seeded order; each takes as B the
eligible language used least so far (ties by a seeded permutation), and as C
the same among the rest. A language is eligible when the reference holds a
phoneme unshared with it. Writes ``work/subspace/items.jsonl``.
"""

import collections
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import steer
from phonint.data import ipapack

SEED = 20260913


def split_tiers(test):
    """Returns ``{group: tier}``.

    Cell by cell (language, corpus) in sorted order, largest group first
    (equal sizes in seeded order), each group to the tier holding fewer of
    the cell's utterances so far.
    """
    cells = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in test:
        cells[(r["lang"], r["corpus"])][r["boot_key"]].append(r["utt"])
    side = {}
    for key in sorted(cells):
        groups = cells[key]
        n = {
            t: sum(len(u) for g, u in groups.items() if side.get(g) == t)
            for t in steer.TIERS
        }
        free = sorted(g for g in groups if g not in side)
        rng = random.Random(f"{SEED}:tier:{key[0]}:{key[1]}")
        rng.shuffle(free)
        free.sort(key=lambda g: -len(groups[g]))
        for g in free:
            ties = {t: rng.random() for t in steer.TIERS}
            t = min(steer.TIERS, key=lambda t: (n[t], ties[t]))
            side[g] = t
            n[t] += len(groups[g])
    return side


def assign(rows, tier, a, marked):
    rs = sorted(rows, key=lambda r: r["utt"])
    random.Random(f"{SEED}:order:{tier}:{a}").shuffle(rs)
    others = [x for x in steer.LANGS if x != a]
    perm_b, perm_c = list(others), list(others)
    random.Random(f"{SEED}:permB:{tier}:{a}").shuffle(perm_b)
    random.Random(f"{SEED}:permC:{tier}:{a}").shuffle(perm_c)
    rank_b = {x: i for i, x in enumerate(perm_b)}
    rank_c = {x: i for i, x in enumerate(perm_c)}
    use_b, use_c = collections.Counter(), collections.Counter()
    out = []
    for i, r in enumerate(rs):
        ph = steer.refs(r)
        npos = {x: steer.n_marked(ph, marked[steer.pair(a, x)]) for x in others}
        elig = [x for x in others if npos[x] > 0]
        b = min(elig, key=lambda x: (use_b[x], rank_b[x])) if elig else None
        if b is not None:
            use_b[b] += 1
        elig = [x for x in elig if x != b] if b is not None else []
        c = min(elig, key=lambda x: (use_c[x], rank_c[x])) if elig else None
        if c is not None:
            use_c[c] += 1
        out.append(
            {
                "utt": r["utt"],
                "lang": a,
                "corpus": r["corpus"],
                "group": r["boot_key"],
                "tier": tier,
                "order": i,
                "dur": r["dur"],
                "phones_ctc": r["phones_ctc"],
                "n_phones": len(ph),
                "target_B": b,
                "n_marked_B": npos[b] if b is not None else None,
                "target_C": c,
                "n_marked_C": npos[c] if c is not None else None,
            }
        )
    return out


def main():
    marked = steer.load_marked()["marked"]
    test = ipapack.rows(split="test")
    side = split_tiers(test)
    items = []
    for tier in steer.TIERS:
        for lang in steer.LANGS:
            rs = [
                r
                for r in test
                if r["lang"] == lang and side[r["boot_key"]] == tier
            ]
            items += assign(rs, tier, lang, marked)
    paths.write_jsonl(steer.items_path(), items)
    for tier in steer.TIERS:
        its = [x for x in items if x["tier"] == tier]
        pairs = {(x["lang"], x["target_B"]) for x in its if x["target_B"]}
        print(
            f"{tier}: {len(its)} items, "
            f"{sum(1 for x in its if x['target_B'])} with a target, "
            f"{len(pairs)} ordered pairs, "
            f"{sum(1 for g in side if side[g] == tier)} groups"
        )


if __name__ == "__main__":
    main()
