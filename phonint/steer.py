"""Steering monolingual speech through the language subspace.

An utterance of language A is edited toward a target language B. Its unshared
phonemes against B are those A's training references use at least
``MIN_HOST`` times and B's never do. Symbols are compared under `fold`, which
keeps every diacritic except length, non-syllabic and nasal marks.

Edits (arms) are named by tags:

  base                                   the unedited decode
  set:<cons>:L<l>:k<k>:<cum|one>:<B|C>   coordinates set to the target centroid
  erase:<cons>:L<l>:k<k>:<cum|one>       coordinates set to the mean centroid
  rand:<cons>:L<l>:k<k>:<cum|one>:s<n>   a shift along a random rank-k subspace,
                                         as long as the ``set...:B`` edit
  pair:<cons>:L<l>:<cum|one>:<B|C>       rank 1 along the A-to-target direction
  pairrand:<cons>:L<l>:<cum|one>:s<n>    a random direction, as long as the
                                         ``pair...:B`` edit

``cum`` edits every block from ``l`` to the last, ``one`` block ``l`` only.
"""

import collections
import functools
import unicodedata

import numpy as np

from phonint import paths
from phonint import phones
from phonint import recall
from phonint import stats
from phonint import subspace

LANGS = subspace.LANGS
MIN_HOST = 3
TIERS = ("select", "report")
READINGS = ("lenient", "strict")
CONSTRUCTIONS = ("raw", "whitened")
K_MAX = subspace.RANK
SECTION = "subspace"
OUTCOMES = recall.OUTCOMES
UNMARKED = ("shared", "rare_host")
TIER_KEYS = OUTCOMES + ("to_partner_marked", "base_match", "tot")
BOOT, BOOT_SEED = 2000, 20260913

fold = recall.fold_all_marks


def pair(a, b):
    """Returns the key ``A>B``: A's phonemes that B lacks."""
    return f"{a}>{b}"


def ordered_pairs(langs=LANGS):
    return [(a, b) for a in langs for b in langs if a != b]


def refs(row):
    return row["phones_ctc"].split()


def notation_tokens(seq):
    """Splits each phone into its base letters.

    Marks and modifier letters are dropped, tie-bar affricates split, ç kept,
    ʀ read as ʁ.
    """
    out = []
    for p in seq:
        for c0 in unicodedata.normalize("NFC", p):
            parts = (c0,) if c0 == "ç" else unicodedata.normalize("NFD", c0)
            for ch in parts:
                if unicodedata.category(ch) in ("Mn", "Lm", "Sk"):
                    continue
                out.append("ʁ" if ch == "ʀ" else ch)
    return out


def marked_from_counts(counts, a, b, min_host=MIN_HOST):
    ca, cb = counts[a], counts[b]
    return frozenset(
        s for s, n in ca.items() if n >= min_host and cb.get(s, 0) == 0
    )


def n_marked(seq, marked):
    return sum(1 for p in seq if fold(p) in marked)


def marked_path(reading="main"):
    name = {"main": "marked_sets.json", "notation": "marked_sets_notation.json"}
    return paths.work(SECTION, name[reading])


def items_path():
    return paths.work(SECTION, "items.jsonl")


def load_marked(reading="main"):
    """Returns ``{"marked": {A>B: frozenset}, "inv": {lang: frozenset}}``."""
    d = paths.read_json(marked_path(reading))
    return {
        "marked": {k: frozenset(v) for k, v in d["marked"].items()},
        "inv": {k: frozenset(v) for k, v in d["inv"].items()},
    }


def load_items(tier=None, targeted=True):
    return [
        r
        for r in paths.read_jsonl(items_path())
        if (tier is None or r["tier"] == tier)
        and (not targeted or r["target_B"])
    ]


@functools.lru_cache(maxsize=1 << 16)
def tiers(gold, hyp, marked, inv_b, marked_ba):
    """Outcome counts of every reference position, by tier.

    Args:
      gold: Tuple of reference phones.
      hyp: Tuple of transcript phones.
      marked: Folded phonemes of A unshared with B.
      inv_b: Folded inventory of B.
      marked_ba: Folded phonemes of B unshared with A.

    Returns:
      ``{tier: {key: n}}`` for ``marked``, ``shared`` (in B's inventory) and
      ``rare_host`` (the rest).
    """
    realized, _ = phones.columns(list(gold), phones.merge_hyp(list(hyp)))
    c = {t: dict.fromkeys(TIER_KEYS, 0) for t in ("marked",) + UNMARKED}
    for g, r in zip(gold, realized, strict=True):
        gf = fold(g)
        if gf in marked:
            t = c["marked"]
        else:
            t = c["shared" if gf in inv_b else "rare_host"]
        t["tot"] += 1
        if r is None:
            t["deleted"] += 1
            continue
        rf = fold(r)
        if rf == gf:
            t["exact"] += 1
            continue
        if rf in marked_ba:
            t["to_partner_marked"] += 1
        if phones.base_fold(r) == phones.base_fold(g):
            t["base_match"] += 1
        t["partner_sub" if rf in inv_b else "neutral_sub"] += 1
    return c


def positions(gold, hyp, marked, inv_b):
    """Returns ``[(folded phone, tier, exact)]`` per reference position."""
    realized, _ = phones.columns(list(gold), phones.merge_hyp(list(hyp)))
    out = []
    for g, r in zip(gold, realized, strict=True):
        gf = fold(g)
        if gf in marked:
            t = "marked"
        else:
            t = "shared" if gf in inv_b else "rare_host"
        out.append((gf, t, int(r is not None and fold(r) == gf)))
    return out


def intrusion(hyp, partner_marked):
    """Returns ``(n, tokens)``: transcript tokens in ``partner_marked``."""
    if not hyp:
        return None
    return sum(1 for p in hyp if fold(p) in partner_marked), len(hyp)


def levenshtein(a, b):
    if not a:
        return len(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(
                min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            )
        prev = cur
    return prev[-1]


def per(hyp, gold):
    """Phone error rate on base symbols (NaN for an empty reference)."""
    g = [phones.base_fold(p) for p in gold]
    if not g:
        return float("nan")
    return levenshtein([phones.base_fold(p) for p in hyp], g) / len(g)


def parse_arm(tag):
    if tag == "base":
        return {"kind": "base", "tag": tag}
    p = tag.split(":")
    kind = p[0]
    if kind in ("pair", "pairrand"):
        if not (
            len(p) == 5
            and p[1] in CONSTRUCTIONS
            and p[2][:1] == "L"
            and p[3] in ("cum", "one")
        ):
            raise ValueError(f"Bad arm tag {tag!r}.")
        d = {
            "kind": kind,
            "tag": tag,
            "construction": p[1],
            "start": int(p[2][1:]),
            "k": 1,
            "span": p[3],
        }
        if kind == "pair":
            d["target"] = p[4]
        else:
            d["seed"] = int(p[4][1:])
            d["partner"] = f"pair:{p[1]}:{p[2]}:{p[3]}:B"
        return d
    n = 5 if kind == "erase" else 6
    if not (
        kind in ("set", "erase", "rand")
        and len(p) == n
        and p[1] in CONSTRUCTIONS
        and p[2][:1] == "L"
        and p[3][:1] == "k"
        and p[4] in ("cum", "one")
    ):
        raise ValueError(f"Bad arm tag {tag!r}.")
    d = {
        "kind": kind,
        "tag": tag,
        "construction": p[1],
        "start": int(p[2][1:]),
        "k": int(p[3][1:]),
        "span": p[4],
    }
    if kind == "set":
        d["target"] = p[5]
    if kind == "rand":
        d["seed"] = int(p[5][1:])
        d["partner"] = f"set:{p[1]}:{p[2]}:{p[3]}:{p[4]}:B"
    return d


def _pair_arms(c, s):
    return [
        f"pair:{c}:L{s}:cum:B",
        f"pair:{c}:L{s}:cum:C",
        f"pairrand:{c}:L{s}:cum:s1",
        f"pairrand:{c}:L{s}:cum:s2",
    ]


def expand_arms(spec, n_blocks):
    """Expands comma-separated tags and presets into a list of arm tags.

    Presets:
      @layers: every start block, both constructions, cum and one, k = 15.
      @ranks:<cons>:<start>: k = 1..15 at one start.
      @controls:<cons>:<start>:<k>: toward B and C and two random shifts at k
        and 15, erasure at k.
      @pair:<cons>:<start>: the pair direction toward B and C, two controls.
      @report:<start>:<k whitened>:<k raw>: the test speakers' arm list:
        a coarse rank curve, the controls at the selected k and at 15, raw at
        its selected k and 15, the pair arms.
    """
    out = []
    for t in spec.split(","):
        if not t:
            continue
        f = t.split(":")
        if t == "@layers":
            out.append("base")
            out += [
                f"set:{c}:L{s}:k{K_MAX}:{sp}:B"
                for c in CONSTRUCTIONS
                for s in range(n_blocks)
                for sp in ("cum", "one")
            ]
        elif f[0] == "@ranks":
            out.append("base")
            out += [
                f"set:{f[1]}:L{f[2]}:k{k}:cum:B" for k in range(1, K_MAX + 1)
            ]
        elif f[0] == "@controls":
            c, s, k = f[1], int(f[2]), int(f[3])
            out.append("base")
            for kk in sorted({k, K_MAX}):
                out += [
                    f"set:{c}:L{s}:k{kk}:cum:B",
                    f"set:{c}:L{s}:k{kk}:cum:C",
                    f"rand:{c}:L{s}:k{kk}:cum:s1",
                    f"rand:{c}:L{s}:k{kk}:cum:s2",
                ]
            out.append(f"erase:{c}:L{s}:k{k}:cum")
        elif f[0] == "@pair":
            out += ["base"] + _pair_arms(f[1], int(f[2]))
        elif f[0] == "@report":
            s, kw, kr = int(f[1]), int(f[2]), int(f[3])
            c = "whitened"
            ks = sorted({1, 2, 3, 5, 8, 10, kw, K_MAX})
            out.append("base")
            out += [f"set:{c}:L{s}:k{k}:cum:B" for k in ks]
            for k in sorted({kw, K_MAX}):
                out += [
                    f"set:{c}:L{s}:k{k}:cum:C",
                    f"rand:{c}:L{s}:k{k}:cum:s1",
                    f"rand:{c}:L{s}:k{k}:cum:s2",
                    f"erase:{c}:L{s}:k{k}:cum",
                ]
            out += [f"set:raw:L{s}:k{kr}:cum:B", f"set:raw:L{s}:k{K_MAX}:cum:B"]
            for cc in CONSTRUCTIONS:
                out += _pair_arms(cc, s)
        else:
            if t.startswith("@"):
                raise ValueError(f"Unknown preset {t!r}.")
            parse_arm(t)
            out.append(t)
    seen = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def arm_blocks(arm, n_blocks):
    if arm["kind"] == "base":
        return []
    if not 0 <= arm["start"] < n_blocks:
        raise ValueError(f"{arm['tag']}: start outside 0..{n_blocks - 1}.")
    if arm["span"] == "cum":
        return list(range(arm["start"], n_blocks))
    return [arm["start"]]


def target_of(arm, item):
    if arm["kind"] not in ("set", "pair"):
        return None
    return item["target_B"] if arm["target"] == "B" else item["target_C"]


def pair_basis(basis, a_lang, t_lang):
    """Returns the rank-1 ``(A1, B1)`` along the A-to-target direction."""
    d = basis.centroid(t_lang) - basis.centroid(a_lang)
    z = basis.B.T @ d
    u = z / np.linalg.norm(z)
    return (basis.A @ u)[:, None], (basis.B @ u)[:, None]


def rand_direction(basis, k, seed, block, a_lang, b_lang):
    """Returns the unit direction of the random control at one block.

    ``c_B - c_A`` projected onto a random rank-k subspace (seed
    ``seed * 1000 + block``), normalized. At rank 1 only its sign follows
    the pair.
    """
    r = subspace.random_basis(basis.C.shape[1], k, seed * 1000 + int(block))
    r = r.astype(np.float64)
    d = basis.centroid(b_lang) - basis.centroid(a_lang)
    v = r @ (r.T @ d)
    return v / np.linalg.norm(v)


def arm_edits(arm, item, bases_of, n_blocks, partner=None):
    """Returns ``{block: (Edit method name, args)}`` for one arm and item.

    Args:
      arm: A `parse_arm` dict.
      item: An item row.
      bases_of: ``bases_of(construction, block)`` returns a `subspace.Basis`.
      n_blocks: Encoder blocks of the model.
      partner: For a random arm, the decoded row of its partner arm, whose
        per-block mean displacement ``disp`` sets the shift's length.

    Returns:
      The edits, or None when the arm has no target for this item.
    """
    t = target_of(arm, item)
    if arm["kind"] in ("set", "pair") and t is None:
        return None
    out = {}
    for b in arm_blocks(arm, n_blocks):
        bb = bases_of(arm["construction"], b)
        k = arm["k"]
        if arm["kind"] == "set":
            out[b] = ("arm_target", (bb.A[:, :k], bb.B[:, :k], bb.centroid(t)))
        elif arm["kind"] == "pair":
            a1, b1 = pair_basis(bb, item["lang"], t)
            out[b] = ("arm_target", (a1, b1, bb.centroid(t)))
        elif arm["kind"] == "erase":
            out[b] = ("arm_target", (bb.A[:, :k], bb.B[:, :k], bb.m))
        else:
            if partner is None:
                raise RuntimeError(f"{arm['tag']}: {arm['partner']} missing.")
            v = rand_direction(
                bb, k, arm["seed"], b, item["lang"], item["target_B"]
            )
            out[b] = ("arm_shift", (float(partner["disp"][str(b)]) * v,))
    return out


def _finite(v):
    if isinstance(v, tuple):
        return all(x is not None and np.isfinite(x) for x in v)
    return v is not None and np.isfinite(v)


def balanced(meta, series, draws=BOOT, seed=BOOT_SEED, add=stats.seqsum):
    """Balanced means with one shared cluster bootstrap.

    The mean over utterances within each source language, then over
    languages; draws resample groups within language.

    Args:
      meta: ``{utt: (lang, group)}``.
      series: ``{name: {utt: value}}``, or ``{utt: (num, den)}`` for a
        language value of ``sum(num) / sum(den)``. Only utterances every
        series defines are used.
      draws: Bootstrap draws.
      seed: Bootstrap seed.
      add: The float sum within a group: `stats.seqsum` (left to right) or
        the builtin ``sum`` (compensated on Python 3.12 and later).

    Returns:
      ``({name: point}, {name: draws}, n_utts, n_groups, n_langs)``, or None.
    """
    keep = None
    for s in series.values():
        ok = {u for u, v in s.items() if _finite(v)}
        keep = ok if keep is None else keep & ok
    if not keep:
        return None
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for u in sorted(keep):
        lang, g = meta[u]
        by[lang][g].append(u)
    rng = np.random.default_rng(seed)
    langs = sorted(by)
    point = {n: [] for n in series}
    boot = {n: np.zeros((draws, len(langs))) for n in series}
    n_groups = 0
    for j, lang in enumerate(langs):
        gs = sorted(by[lang])
        n_groups += len(gs)
        cnt = np.array([len(by[lang][g]) for g in gs], dtype=float)
        idx = rng.integers(0, len(gs), size=(draws, len(gs)))
        den = cnt[idx].sum(1)
        for n, s in series.items():
            if isinstance(s[by[lang][gs[0]][0]], tuple):
                num = np.array(
                    [add(s[u][0] for u in by[lang][g]) for g in gs],
                    dtype=float,
                )
                dd = np.array(
                    [add(s[u][1] for u in by[lang][g]) for g in gs],
                    dtype=float,
                )
                point[n].append(num.sum() / dd.sum())
                boot[n][:, j] = num[idx].sum(1) / dd[idx].sum(1)
                continue
            tot = np.array([add(s[u] for u in by[lang][g]) for g in gs])
            point[n].append(tot.sum() / cnt.sum())
            boot[n][:, j] = tot[idx].sum(1) / den
    return (
        {n: float(np.mean(v)) for n, v in point.items()},
        {n: boot[n].mean(1) for n in series},
        len(keep),
        n_groups,
        len(langs),
    )


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
