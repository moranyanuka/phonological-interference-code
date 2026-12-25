"""Steering the TTS's language subspace on monolingual utterances.

An utterance of language A is generated from its IPA while every decode step
of blocks 14 to 22 is edited. Arms:

  base       no edit;
  toward_B   the rank-15 coordinates set to those of B's centroid;
  toward_C   the same toward a third language C;
  pair_B     rank 1, along the direction from A's centroid to B's;
  erase      the rank-15 coordinates set to the mean of the 16 centroids;
  rand1/2    a shift of the size ``toward_B`` realized at each block, along
             ``c_B - c_A`` projected onto a random rank-15 subspace (seed 1, 2).

Scoring compares the transcript of the generated speech with the IPA the model
was given. Symbols are compared after `recall.fold_all_marks`. A phoneme is
unshared for A against B when A's training references use it at least three
times and B's never do. At each unshared position the aligned token is an exact
match, a partner phoneme (in B's inventory), another phoneme, or a deletion;
lenient recall keeps exact matches and other phonemes, strict recall exact
matches only. Shared recall is the exact-match recall of every other position.
Intervals resample utterances within each source language (2,000 draws); a
language's value is the mean over its utterances, and the reported value the
mean over languages.
"""

import collections
import math

import numpy as np

from phonint import phones
from phonint import recall
from phonint import stats
from phonint import subspace

LANGS = subspace.LANGS
D = 896
START = 14
BLOCKS = tuple(range(START, 23))
RANK = 15
MIN_COUNT = 3
SEEDS = (0, 1, 2, 3)
EXCLUDED = frozenset({"ko_kr", "zu_za", "rw", "vi_vn"})
SCOPES = ("headline", "excluded")
ARMS = {
    "base": {"kind": "base", "seeds": SEEDS},
    "toward_B": {"kind": "set", "target": "B", "seeds": SEEDS},
    "pair_B": {"kind": "pair", "target": "B", "seeds": SEEDS},
    "erase": {"kind": "erase", "seeds": SEEDS},
    "rand1": {"kind": "rand", "seed": 1, "partner": "toward_B", "seeds": SEEDS},
    "toward_C": {"kind": "set", "target": "C", "seeds": (0,)},
    "rand2": {"kind": "rand", "seed": 2, "partner": "toward_B", "seeds": (0,)},
}
SCOPE_ARMS = {"headline": tuple(ARMS), "excluded": ("base", "toward_B")}
BOOT, BOOT_SEED = 2000, 20260913
GATE_SELF_PER, GATE_LEN = 0.5, (0.5, 1.5)
OUTCOMES = ("exact", "partner_sub", "neutral_sub", "deleted")
TIERS = ("unshared", "shared", "rare")
TIER_KEYS = OUTCOMES + ("to_partner_unshared", "base_match", "tot")
SHARED_OUT = OUTCOMES + ("to_partner_unshared",)

fold = recall.fold_all_marks


def pair(a, b):
    return f"{a}>{b}"


def unshared_sets(counts, min_count=MIN_COUNT):
    """``{"A>B": frozenset}`` for every ordered pair of languages."""
    out = {}
    for a in LANGS:
        for b in LANGS:
            if a != b:
                ca, cb = counts[a], counts[b]
                out[pair(a, b)] = frozenset(
                    s for s, n in ca.items() if n >= min_count and not cb.get(s)
                )
    return out


def scoped(items, scope):
    """Items of a scope; a control C among the excluded targets is dropped."""
    out = []
    for it in items:
        if (it["target_B"] in EXCLUDED) != (scope == "excluded"):
            continue
        if scope == "excluded" or it.get("target_C") in EXCLUDED:
            it = dict(it, target_C=None)
        out.append(it)
    return out


def arm_target(arm, item):
    spec = ARMS[arm]
    if spec["kind"] in ("set", "pair"):
        return item["target_B"] if spec["target"] == "B" else item["target_C"]
    return None


def due(arm, item):
    """Whether ``arm`` is generated for ``item``."""
    return not (ARMS[arm].get("target") == "C" and not item["target_C"])


def _pair_basis(b, a_lang, t_lang):
    d = b.centroid(t_lang) - b.centroid(a_lang)
    z = b.B.T @ d
    u = z / np.linalg.norm(z)
    return (b.A @ u)[:, None], (b.B @ u)[:, None]


def _rand_direction(b, k, seed, block, a_lang, t_lang):
    R = subspace.random_basis(D, k, seed * 1000 + block).astype(np.float64)
    d = b.centroid(t_lang) - b.centroid(a_lang)
    r = R @ (R.T @ d)
    return r / np.linalg.norm(r)


def edit(arm, basis, block, item, partner_disp=None):
    """The edit for one block: ``("set", A, B, c)`` or ``("shift", v)``."""
    spec = ARMS[arm]
    a_lang = item["lang"]
    if spec["kind"] == "set":
        A, B = basis.rank(RANK)
        return ("set", A, B, basis.centroid(arm_target(arm, item)))
    if spec["kind"] == "pair":
        t = arm_target(arm, item)
        A1, B1 = _pair_basis(basis, a_lang, t)
        return ("set", A1, B1, basis.centroid(t))
    if spec["kind"] == "erase":
        A, B = basis.rank(RANK)
        return ("set", A, B, basis.m)
    if spec["kind"] == "rand":
        u = _rand_direction(
            basis, RANK, spec["seed"], block, a_lang, item["target_B"]
        )
        return ("shift", u * float(partner_disp))
    raise ValueError(arm)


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
    """Phone error rate on base symbols (`phones.base_fold`)."""
    if not gold:
        return float("nan")
    g = [phones.base_fold(p) for p in gold]
    return levenshtein([phones.base_fold(p) for p in hyp], g) / len(g)


_DIST = []


def fer(hyp, gold):
    """PanPhon feature edit distance over the reference length."""
    if not gold:
        return float("nan")
    if not _DIST:
        from panphon import distance

        _DIST.append(distance.Distance())
    try:
        return _DIST[0].feature_edit_distance(
            "".join(hyp), "".join(gold)
        ) / len(gold)
    except Exception:  # noqa: BLE001
        return float("nan")


def tiers(gold, hyp, unshared, partner_inv, partner_unshared):
    """Outcome counts per tier (unshared, shared, rare) for one transcript."""
    realized, _ = phones.columns(list(gold), phones.merge_hyp(list(hyp)))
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
    return c


def intrusion(hyp, partner_unshared):
    """Tokens in ``partner_unshared`` per 100 tokens, or None."""
    if not hyp or not partner_unshared:
        return None
    return 100.0 * sum(1 for p in hyp if fold(p) in partner_unshared) / len(hyp)


def recall_of(o, reading):
    return (o["exact"] + (o["neutral_sub"] if reading == "lenient" else 0)) / o[
        "tot"
    ]


def _shared(t):
    return {k: t["shared"][k] + t["rare"][k] for k in TIER_KEYS}


def shared_recall(u):
    return u["exact"] / u["tot"] if u and u["tot"] else None


def score(items, rows, sets):
    """``{arm: {unit: record}}`` for every unit with a transcript.

    Args:
      items: Unit rows (``utt``, ``lang``, ``group``, ``phones``, targets).
      rows: ``{(unit, arm): transcript}``.
      sets: ``{"unshared": {"A>B": set}, "inv": {lang: set}}``.
    """
    un, inv = sets["unshared"], sets["inv"]
    arms = sorted({a for _, a in rows})
    recs = collections.defaultdict(dict)
    for it in items:
        A, B, Cl = it["lang"], it["target_B"], it["target_C"]
        gold = it["phones"].split()
        base = rows.get((it["utt"], "base"))
        mBA = un[pair(B, A)]
        for arm in arms:
            ph = rows.get((it["utt"], arm))
            if ph is None:
                continue
            t = tiers(gold, ph, un[pair(A, B)], inv[B], mBA)
            if not t["unshared"]["tot"]:
                raise SystemExit(f"{it['utt']}: nothing unshared against {B}")
            oB = {k: t["unshared"][k] for k in OUTCOMES + ("tot",)}
            rec = {
                "lang": A,
                "oB": oB,
                "t": t,
                "u": _shared(t),
                "intrB": intrusion(ph, mBA),
                "per_ref": float(per(ph, gold)),
                "fer_ref": float(fer(ph, gold)),
            }
            if Cl:
                tc = tiers(gold, ph, un[pair(A, Cl)], inv[Cl], frozenset())
                if tc["unshared"]["tot"]:
                    rec["oC"] = {
                        k: tc["unshared"][k] for k in OUTCOMES + ("tot",)
                    }
                rec["intrBnotC"] = intrusion(ph, mBA - inv[Cl])
            if base:
                rec["self_per"] = float(per(ph, base))
                rec["len_ratio"] = len(ph) / len(base)
            recs[arm][it["utt"]] = rec
    return recs


def _ok(v):
    if isinstance(v, tuple):
        return all(x is not None and math.isfinite(x) for x in v)
    return v is not None and math.isfinite(v)


def balanced(meta, series, draws=BOOT, seed=BOOT_SEED):
    """Language-balanced means with shared bootstrap draws.

    Args:
      meta: ``{unit: (lang, group)}``.
      series: ``{name: {unit: value}}``, or ``{unit: (num, den)}`` pooled
        within a language.
      draws: Bootstrap draws.
      seed: Seed of the draws, the same for every call.

    Returns:
      ``({name: point}, {name: draws}, n_units, n_groups, n_langs)`` over the
      units every series defines, or None.
    """
    keep = None
    for s in series.values():
        ok = {u for u, v in s.items() if _ok(v)}
        keep = ok if keep is None else keep & ok
    if not keep:
        return None
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for u in sorted(keep):
        L, g = meta[u]
        by[L][g].append(u)
    rng = np.random.default_rng(seed)
    langs = sorted(by)
    point = {n: [] for n in series}
    boot = {n: np.zeros((draws, len(langs))) for n in series}
    n_groups = 0
    for j, L in enumerate(langs):
        gs = sorted(by[L])
        n_groups += len(gs)
        cnt = np.array([len(by[L][g]) for g in gs], dtype=float)
        idx = rng.integers(0, len(gs), size=(draws, len(gs)))
        den = cnt[idx].sum(1)
        for n, s in series.items():
            if isinstance(s[by[L][gs[0]][0]], tuple):
                num = np.array(
                    [stats.seqsum(s[u][0] for u in by[L][g]) for g in gs],
                    dtype=float,
                )
                dd = np.array(
                    [stats.seqsum(s[u][1] for u in by[L][g]) for g in gs],
                    dtype=float,
                )
                point[n].append(num.sum() / dd.sum())
                boot[n][:, j] = num[idx].sum(1) / dd[idx].sum(1)
                continue
            tot = np.array([stats.seqsum(s[u] for u in by[L][g]) for g in gs])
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


def _delta(meta, d, rb):
    b = balanced(meta, {"d": d, "rb": rb})
    return {
        "value": b[0]["d"],
        "ci": ci(b[1]["d"]),
        "base": b[0]["rb"],
        "rel": b[0]["d"] / b[0]["rb"] if b[0]["rb"] else None,
        "rel_ci": ci(b[1]["d"] / b[1]["rb"]),
        "n_units": b[2],
        "n_groups": b[3],
        "n_langs": b[4],
    }


def _one(meta, d):
    b = balanced(meta, {"d": d})
    if not b:
        return None
    return {"value": b[0]["d"], "ci": ci(b[1]["d"]), "n_units": b[2]}


def summarize(arm, recs, meta):
    """Levels of one arm and, against ``base`` at the same seed, its drops."""
    R = recs[arm]
    base = recs.get("base", {})
    out = {"n_units": len(R)}
    lv = {
        f"recall_{rd}": {u: recall_of(r["oB"], rd) for u, r in R.items()}
        for rd in ("lenient", "strict")
    }
    lv["intr_B"] = {u: r["intrB"] for u, r in R.items()}
    lv["intr_B_notC"] = {u: r.get("intrBnotC") for u, r in R.items()}
    lv["per_ref"] = {u: r["per_ref"] for u, r in R.items()}
    lv["fer_ref"] = {u: r["fer_ref"] for u, r in R.items()}
    for o in OUTCOMES:
        lv[f"share_{o}"] = {
            u: r["oB"][o] / r["oB"]["tot"] for u, r in R.items()
        }
    lv["recall_shared"] = {u: shared_recall(r["u"]) for u, r in R.items()}
    for o in SHARED_OUT:
        lv[f"share_shared_{o}"] = {
            u: r["u"][o] / r["u"]["tot"] if r["u"]["tot"] else None
            for u, r in R.items()
        }
    levels = {}
    for name, s in lv.items():
        b = balanced(meta, {name: s})
        if b:
            levels[name] = {
                "value": b[0][name],
                "ci": ci(b[1][name]),
                "n_units": b[2],
                "n_groups": b[3],
            }
    out["levels"] = levels
    out["tier_positions"] = {
        t: {k: sum(r["t"][t][k] for r in R.values()) for k in TIER_KEYS}
        for t in TIERS
    }
    if arm == "base" or not base:
        return out
    both = [u for u in R if u in base]
    sp = [R[u]["self_per"] for u in both if R[u].get("self_per") is not None]
    lr = [R[u]["len_ratio"] for u in both if R[u].get("len_ratio") is not None]
    med_sp = float(np.median(sp)) if sp else None
    med_lr = float(np.median(lr)) if lr else None
    out["gate"] = {
        "median_self_per": med_sp,
        "median_len_ratio": med_lr,
        "in_range": bool(
            med_sp is not None
            and med_sp <= GATE_SELF_PER
            and GATE_LEN[0] <= med_lr <= GATE_LEN[1]
        ),
    }
    delta = {}
    for rd in ("lenient", "strict"):
        delta[rd] = _delta(
            meta,
            {
                u: recall_of(base[u]["oB"], rd) - recall_of(R[u]["oB"], rd)
                for u in both
            },
            {u: recall_of(base[u]["oB"], rd) for u in both},
        )
    ub = [u for u in both if base[u]["u"]["tot"] and R[u]["u"]["tot"]]
    du = {u: shared_recall(base[u]["u"]) - shared_recall(R[u]["u"]) for u in ub}
    rbu = {u: shared_recall(base[u]["u"]) for u in ub}
    delta["shared"] = _delta(meta, du, rbu)
    out["delta"] = delta
    spec, prof = {}, {}
    for rd in ("lenient", "strict"):
        dm = {
            u: recall_of(base[u]["oB"], rd) - recall_of(R[u]["oB"], rd)
            for u in ub
        }
        bm = {u: recall_of(base[u]["oB"], rd) for u in ub}
        b = balanced(meta, {"s": {u: dm[u] - du[u] for u in ub}})
        spec[rd] = {
            "value": b[0]["s"],
            "ci": ci(b[1]["s"]),
            "n_units": b[2],
            "n_groups": b[3],
        }
        b = balanced(meta, {"dm": dm, "bm": bm, "du": du, "bu": rbu})
        rm, ru = b[0]["dm"] / b[0]["bm"], b[0]["du"] / b[0]["bu"]
        drm, dru = b[1]["dm"] / b[1]["bm"], b[1]["du"] / b[1]["bu"]
        ok = bool(np.all(drm > 0))
        prof[rd] = {
            "value": ru / rm if rm > 0 else None,
            "ci": ci(dru / drm) if ok else None,
            "rel_unshared": rm,
            "rel_shared": ru,
            "n_units": b[2],
            "n_groups": b[3],
        }
    out["specificity"], out["profile"] = spec, prof
    out["d_outcome"] = {
        o: _one(
            meta,
            {
                u: R[u]["oB"][o] / R[u]["oB"]["tot"]
                - base[u]["oB"][o] / base[u]["oB"]["tot"]
                for u in both
            },
        )
        for o in OUTCOMES
    }
    out["d_outcome_shared"] = {
        o: _one(
            meta,
            {
                u: R[u]["u"][o] / R[u]["u"]["tot"]
                - base[u]["u"][o] / base[u]["u"]["tot"]
                for u in ub
            },
        )
        for o in SHARED_OUT
    }
    for key, name in (("intrB", "d_intr_B"), ("intrBnotC", "d_intr_B_notC")):
        d = {
            u: R[u][key] - base[u][key]
            if R[u].get(key) is not None and base[u].get(key) is not None
            else None
            for u in both
        }
        v = _one(meta, d)
        if v:
            out[name] = v
    if ARMS[arm].get("target") == "C":
        dc = {
            u: recall_of(base[u]["oC"], "lenient")
            - recall_of(R[u]["oC"], "lenient")
            for u in both
            if R[u].get("oC") and base[u].get("oC")
        }
        v = _one(meta, dc)
        if v:
            out["delta_C"] = v
    return out


def contrasts(recs, meta):
    """Paired arm-against-arm contrasts, each on its own bootstrap draws.

    ``pair_B``: the pair arm's drop over ``toward_B``'s (``ratio``) and their
    difference. ``rand1``/``rand2``: recall under the shift minus recall under
    ``toward_B`` (unshared, lenient), and ``*_shared`` the same on shared
    positions. ``toward_C``: B-only phonemes per 100 tokens (those neither A
    nor C uses) under ``toward_B`` minus under ``toward_C``.
    """
    out = {}
    lr = "lenient"
    if {"base", "toward_B", "pair_B"} <= set(recs):
        Bs, G, P = recs["base"], recs["toward_B"], recs["pair_B"]
        us = [u for u in P if u in G and u in Bs]
        dg = {
            u: recall_of(Bs[u]["oB"], lr) - recall_of(G[u]["oB"], lr)
            for u in us
        }
        dp = {
            u: recall_of(Bs[u]["oB"], lr) - recall_of(P[u]["oB"], lr)
            for u in us
        }
        b = balanced(meta, {"g": dg, "p": dp})
        if b:
            out["pair_B"] = {
                "vs": "toward_B",
                "ratio": b[0]["p"] / b[0]["g"],
                "ratio_ci": ci(b[1]["p"] / b[1]["g"]),
                "diff": b[0]["g"] - b[0]["p"],
                "diff_ci": ci(b[1]["g"] - b[1]["p"]),
                "delta_pair": b[0]["p"],
                "delta_set": b[0]["g"],
                "n_units": b[2],
                "n_groups": b[3],
            }
    for arm in sorted(recs):
        spec = ARMS[arm]
        if spec["kind"] == "rand" and spec["partner"] in recs:
            R, P = recs[arm], recs[spec["partner"]]
            du = {
                u: shared_recall(R[u]["u"]) - shared_recall(P[u]["u"])
                for u in R
                if u in P and R[u]["u"]["tot"]
            }
            bu = balanced(meta, {"d": du})
            if bu:
                out[f"{arm}_shared"] = {
                    "vs": spec["partner"],
                    "value": bu[0]["d"],
                    "ci": ci(bu[1]["d"]),
                    "n_units": bu[2],
                    "n_groups": bu[3],
                }
            d = {
                u: recall_of(R[u]["oB"], lr) - recall_of(P[u]["oB"], lr)
                for u in R
                if u in P
            }
            other = spec["partner"]
        elif spec.get("target") == "C" and "toward_B" in recs:
            R, P = recs[arm], recs["toward_B"]
            d = {
                u: P[u]["intrBnotC"] - R[u]["intrBnotC"]
                for u in R
                if u in P
                and R[u].get("intrBnotC") is not None
                and P[u].get("intrBnotC") is not None
            }
            other = "toward_B"
        else:
            continue
        b = balanced(meta, {"d": d})
        if b:
            out[arm] = {
                "vs": other,
                "value": b[0]["d"],
                "ci": ci(b[1]["d"]),
                "n_units": b[2],
                "n_groups": b[3],
            }
    return out
