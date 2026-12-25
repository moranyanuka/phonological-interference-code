"""Unshared-phoneme recall, the interference metric, for any code-switched data.

A phoneme is unshared for language A of a pair (A, B) when A's references use
it at least ``min_count`` times and B's never do. At each unshared reference
position the aligned token is an exact match, a partner phoneme (in B's
inventory), another phoneme, or a deletion. Lenient recall keeps exact matches
and other phonemes; strict recall keeps exact matches only. Shared recall is the
strict recall of every position that is not unshared.

Symbols are compared after `fold`: NFC; length, tie, non-syllabic and nasal
marks removed; other diacritics removed except aspiration, rhoticity,
velarization and the cedilla; ʀ/ʁ and g/ɡ merged.
"""

import collections
import functools
import unicodedata

from phonint import phones

_STRIP = "ːˑ̯̃"
KEPT_MARKS = frozenset("ʰ˞̴̧")
MIN_COUNT = 3
TIERS = ("unshared", "shared", "rare")
OUTCOMES = ("exact", "partner_sub", "neutral_sub", "deleted")
TIER_KEYS = OUTCOMES + ("to_partner_unshared", "base_match", "tot")


def _is_mark(c):
    return unicodedata.category(c) in ("Mn", "Mc", "Me", "Lm", "Sk")


def _norm(s):
    return unicodedata.normalize("NFC", s).replace("ʀ", "ʁ").replace("g", "ɡ")


def fold(sym):
    """Returns the comparison form of a phone symbol."""
    nfd = unicodedata.normalize("NFD", sym)
    return _norm(
        "".join(
            c
            for c in nfd
            if c not in _STRIP and not (c not in KEPT_MARKS and _is_mark(c))
        )
    )


def fold_all_marks(sym):
    """Like `fold`, keeping every diacritic but length, non-syllabic and nasal.

    The tie bar stays.
    """
    nfd = unicodedata.normalize("NFD", sym)
    return _norm("".join(c for c in nfd if c not in _STRIP))


def unshared_sets(counts, min_count=MIN_COUNT):
    """Unshared phonemes of a language pair.

    Args:
      counts: ``{lang: Counter}`` of folded reference symbols, two languages.
      min_count: Occurrences a symbol needs to count as unshared.

    Returns:
      ``{"unshared": {lang: frozenset}, "inventory": {lang: frozenset},
      "counts": {lang: {sym: n}}}``.
    """
    (la, ca), (lb, cb) = counts.items()
    un = {
        la: frozenset(
            s for s, n in ca.items() if n >= min_count and s not in cb
        ),
        lb: frozenset(
            s for s, n in cb.items() if n >= min_count and s not in ca
        ),
    }
    return {
        "unshared": un,
        "inventory": {la: frozenset(ca), lb: frozenset(cb)},
        "counts": {
            la: {s: ca[s] for s in un[la]},
            lb: {s: cb[s] for s in un[lb]},
        },
    }


def check_minor_marks(raw_counts, floor=MIN_COUNT):
    """Raises if references use a diacritic `fold` drops ``floor`` times."""
    per = collections.Counter()
    for s, n in raw_counts.items():
        for c in set(unicodedata.normalize("NFD", s)):
            if c not in _STRIP and c not in KEPT_MARKS and _is_mark(c):
                per[c] += n
    stale = {f"U+{ord(c):04X}": n for c, n in per.items() if n >= floor}
    if stale:
        raise SystemExit(f"Add {stale} to recall.KEPT_MARKS before scoring.")


@functools.lru_cache(maxsize=1 << 18)
def span_tiers(gold, hyp, unshared, partner_inv, partner_unshared):
    """Outcome counts per tier for one span.

    Args:
      gold: Tuple of reference phones.
      hyp: Tuple of transcript phones.
      unshared: Folded unshared symbols of the span's language.
      partner_inv: Folded inventory of the partner language.
      partner_unshared: Folded unshared symbols of the partner language.

    Returns:
      ``({tier: {key: n}}, leftover insertions, reference length)``.
    """
    realized, loose = phones.columns(list(gold), phones.merge_hyp(list(hyp)))
    c = {t: dict.fromkeys(TIER_KEYS, 0) for t in TIERS}
    for g, r in zip(gold, realized, strict=True):
        gf = fold(g)
        if gf in unshared:
            t = c["unshared"]
        else:
            t = c["shared" if gf in partner_inv else "rare"]
        t["tot"] += 1
        if r is None:
            t["deleted"] += 1
            continue
        rf = fold(r)
        if rf == gf:
            t["exact"] += 1
            continue
        if rf in partner_unshared:
            t["to_partner_unshared"] += 1
        if phones.base_fold(r) == phones.base_fold(g):
            t["base_match"] += 1
        t["partner_sub" if rf in partner_inv else "neutral_sub"] += 1
    return c, len(loose), len(gold)


def empty_tiers():
    return {t: dict.fromkeys(TIER_KEYS, 0) for t in TIERS}


def add_tiers(acc, c):
    for t in TIERS:
        for k in TIER_KEYS:
            acc[t][k] += c[t][k]


def unshared_recall(tiers, reading="lenient"):
    """Returns ``(hit, tot)`` over the unshared tier, or None if empty."""
    m = tiers["unshared"]
    if not m["tot"]:
        return None
    return m["exact"] + (m["neutral_sub"] if reading == "lenient" else 0), m[
        "tot"
    ]


def shared_recall(tiers):
    """Returns ``(hit, tot)`` exact matches outside the unshared tier."""
    tot = tiers["shared"]["tot"] + tiers["rare"]["tot"]
    if not tot:
        return None
    return tiers["shared"]["exact"] + tiers["rare"]["exact"], tot


def score_span(gold, hyp, unshared, partner_inventory, partner_unshared=()):
    """Scores one span of new data.

    Args:
      gold: Reference phones.
      hyp: Transcript phones.
      unshared: Folded unshared symbols of the span's language.
      partner_inventory: Folded inventory of the other language.
      partner_unshared: Folded unshared symbols of the other language.

    Returns:
      ``{"lenient", "strict", "shared"}`` recalls (or None) and ``outcomes``.
    """
    c, _, _ = span_tiers(
        tuple(gold),
        tuple(hyp),
        frozenset(unshared),
        frozenset(partner_inventory),
        frozenset(partner_unshared),
    )

    def frac(v):
        return None if v is None else v[0] / v[1]

    return {
        "lenient": frac(unshared_recall(c, "lenient")),
        "strict": frac(unshared_recall(c, "strict")),
        "shared": frac(shared_recall(c)),
        "outcomes": {k: c["unshared"][k] for k in OUTCOMES + ("tot",)},
    }
