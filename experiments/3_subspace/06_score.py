"""Scores the steering decodes: recall, outcomes, intrusion and paired drops.

Usage:
  python experiments/3_subspace/06_score.py --model xeus --tier report

Reads ``work/subspace/decodes/<model>_<tier>/`` and writes
``results/steer_<model>_<tier>.json``. The unit is one utterance of language A
with a target B; every number is balanced (mean over utterances within a
language, then over languages) with a 95% bootstrap interval over speaker
groups within language (2,000 draws, shared by every series of one quantity).

Per arm (``arms.<tag>``):
  levels.recall_lenient  recall of A's phonemes unshared with B: a hit is the
                         phoneme written back or (lenient) a phoneme B never
                         uses; ``recall_strict`` counts exact matches only.
  levels.recall_unmarked exact-match recall of every other position.
  levels.intr_B_notC     transcript tokens per 100 that B uses and A and C
                         do not (items with a C and such phonemes).
  delta.<reading>        recall(base) - recall(arm), paired per utterance;
                         ``rel`` is the drop over base recall.
  delta.unmarked         the same for the other positions.
  delta.notation_lenient the lenient drop over base letters.
  profile.strict         unmarked relative drop over the strict unmarked
                         one; 0 means the rest is untouched.
  d_outcome              change in the share of unshared positions written
                         exactly, as a phoneme of B, as another phoneme, or
                         deleted.
  d_intr_B_notC          change in ``intr_B_notC``.
  delta_C                for arms toward C: the lenient drop against C.
  gate                   median PER against base (self PER) and length ratio.

``contrasts``: ``F2`` the set arm's drop minus its random control's (``F2U``
on the other positions), ``F3`` intrusion under the B edit minus the C edit,
``PAIR`` the pair arm's drop over the rank-15 set arm's.

On the development tier ``selection`` applies the start-block rule: among arms
with median self PER at most 0.5 and length ratio in [0.5, 1.5], the latest
start whose cumulative rank-15 drop reaches 0.9 of the largest
(``start_star``; ``start_earliest`` is the earliest such start), and the
smallest rank reaching 0.9 of rank 15 there (``k_star``).
"""

import argparse
import collections
import concurrent.futures
import multiprocessing
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from phonint import paths
from phonint import steer

GATE_SELF_PER, GATE_LEN = 0.5, (0.5, 1.5)
SAT = 0.9
OUTCOMES = steer.OUTCOMES
UNMARKED = steer.UNMARKED
UOUT = {
    "exact": "exact",
    "partner_sub": "partner_sub",
    "neutral_sub": "neutral_sub",
    "deleted": "deleted",
    "to_partner_marked": "to_B_marked",
}
_G = {}


def load_rows(model, tier):
    d = paths.work(steer.SECTION, "decodes", f"{model}_{tier}", make=False)
    rows = {}
    for f in sorted(d.glob("shard*.jsonl")):
        for r in paths.read_jsonl(f):
            key = (r["utt"], r["arm"])
            if key in rows and rows[key]["phones"] != r["phones"]:
                raise SystemExit(f"{key} has two different transcripts.")
            rows[key] = r
    if not rows:
        raise SystemExit(f"No decodes under {d}.")
    return rows


def recall_of(o, reading):
    hit = o["exact"] + (o["neutral_sub"] if reading == "lenient" else 0)
    return hit / o["tot"]


def _marked_outcomes(t):
    m = t["marked"]
    return {k: m[k] for k in OUTCOMES + ("tot",)} if m["tot"] else None


def _unmarked(t):
    return {k: sum(t[x][k] for x in UNMARKED) for k in steer.TIER_KEYS}


def score(items, rows, M, Mn):
    """Returns ``{arm: {utt: record}}``."""
    arms = sorted({a for (_, a) in rows})
    recs = collections.defaultdict(dict)
    for it in items:
        a, b, c = it["lang"], it["target_B"], it["target_C"]
        gold = tuple(steer.refs(it))
        gold_n = tuple(steer.notation_tokens(gold))
        m_ab, inv_b = M["marked"][steer.pair(a, b)], M["inv"][b]
        m_ba = M["marked"][steer.pair(b, a)]
        base = rows.get((it["utt"], "base"))
        sizes = set()
        for arm in arms:
            r = rows.get((it["utt"], arm))
            if r is None:
                continue
            ph = tuple(r["phones"])
            t = steer.tiers(gold, ph, m_ab, inv_b, m_ba)
            o_b = _marked_outcomes(t)
            if o_b is None:
                raise SystemExit(f"{it['utt']}: no phoneme unshared with {b}.")
            ib = steer.intrusion(ph, m_ba) if m_ba else None
            rec = {
                "lang": a,
                "oB": o_b,
                "intrB": 100.0 * ib[0] / ib[1] if ib else None,
                "per_ref": float(steer.per(ph, gold)),
                "tU": {x: dict(t[x]) for x in UNMARKED},
                "u": _unmarked(t),
            }
            sizes.add(tuple(t[x]["tot"] for x in ("marked",) + UNMARKED))
            if c:
                tc = steer.tiers(
                    gold, ph, M["marked"][steer.pair(a, c)], M["inv"][c], m_ba
                )
                rec["oC"] = _marked_outcomes(tc)
                not_c = m_ba - M["inv"][c]
                ic = steer.intrusion(ph, not_c) if not_c else None
                rec["intrBnotC"] = 100.0 * ic[0] / ic[1] if ic else None
            tn = steer.tiers(
                gold_n,
                tuple(steer.notation_tokens(ph)),
                Mn["marked"][steer.pair(a, b)],
                Mn["inv"][b],
                Mn["marked"][steer.pair(b, a)],
            )
            rec["oBn"] = _marked_outcomes(tn)
            rec["uN"] = _unmarked(tn)
            if base is not None and base["phones"]:
                rec["self_per"] = float(steer.per(ph, base["phones"]))
                rec["len_ratio"] = len(ph) / len(base["phones"])
            recs[arm][it["utt"]] = rec
        if len(sizes) > 1 or (sizes and sum(next(iter(sizes))) != len(gold)):
            raise SystemExit(f"{it['utt']}: tier sizes {sizes} differ.")
        if sizes and next(iter(sizes))[0] != it["n_marked_B"]:
            raise SystemExit(f"{it['utt']}: unshared count differs from items.")
    return recs


def check_displacement(rows):
    """Checks that each random shift is as long as its partner's, per block."""
    worst = 0.0
    for (utt, arm), r in rows.items():
        x = steer.parse_arm(arm)
        if x["kind"] not in ("rand", "pairrand"):
            continue
        p = rows[(utt, x["partner"])]
        for b in r["blocks"]:
            e = abs(r["disp"][str(b)] - p["disp"][str(b)])
            worst = max(worst, e / max(p["disp"][str(b)], 1e-9))
    if worst >= 1e-3:
        raise SystemExit(f"A random shift differs from its partner by {worst}.")


def u_recall(u):
    return u["exact"] / u["tot"] if u and u["tot"] else None


def _level(meta, name, s):
    b = steer.balanced(meta, {name: s})
    if not b:
        return None
    return {
        "value": b[0][name],
        "ci": steer.ci(b[1][name]),
        "n_utts": b[2],
        "n_groups": b[3],
    }


def _drop(meta, d, rb, with_rel_ci=True):
    b = steer.balanced(meta, {"d": d, "rb": rb})
    out = {
        "value": b[0]["d"],
        "ci": steer.ci(b[1]["d"]),
        "base": b[0]["rb"],
        "rel": b[0]["d"] / b[0]["rb"] if b[0]["rb"] else None,
    }
    if with_rel_ci:
        out["rel_ci"] = steer.ci(b[1]["d"] / b[1]["rb"])
    out.update(n_utts=b[2], n_groups=b[3])
    if with_rel_ci:
        out["n_langs"] = b[4]
    return out


def _micro(meta, hb, ha):
    b = steer.balanced(meta, {"b": hb, "a": ha})
    return {
        "value": b[0]["b"] - b[0]["a"],
        "ci": steer.ci(b[1]["b"] - b[1]["a"]),
        "base": b[0]["b"],
        "n_utts": b[2],
        "n_groups": b[3],
    }


def summarize_arm(arm, recs, meta):
    R = recs[arm]
    base = recs.get("base", {})
    lv = {}
    for reading in steer.READINGS:
        lv[f"recall_{reading}"] = {
            u: recall_of(r["oB"], reading) for u, r in R.items()
        }
    lv["recall_micro"] = {
        u: (r["oB"]["exact"] + r["oB"]["neutral_sub"], r["oB"]["tot"])
        for u, r in R.items()
    }
    lv["recall_notation"] = {
        u: recall_of(r["oBn"], "lenient") if r["oBn"] else None
        for u, r in R.items()
    }
    lv["intr_B"] = {u: r["intrB"] for u, r in R.items()}
    lv["intr_B_notC"] = {u: r.get("intrBnotC") for u, r in R.items()}
    lv["per_ref"] = {u: r["per_ref"] for u, r in R.items()}
    for o in OUTCOMES:
        lv[f"share_{o}"] = {
            u: r["oB"][o] / r["oB"]["tot"] for u, r in R.items()
        }
    lv["recall_unmarked"] = {u: u_recall(r["u"]) for u, r in R.items()}
    lv["recall_unmarked_micro"] = {
        u: (r["u"]["exact"], r["u"]["tot"]) if r["u"]["tot"] else None
        for u, r in R.items()
    }
    lv["recall_unmarked_notation"] = {
        u: u_recall(r["uN"]) for u, r in R.items()
    }
    for o, name in UOUT.items():
        lv[f"share_unmarked_{name}"] = {
            u: r["u"][o] / r["u"]["tot"] if r["u"]["tot"] else None
            for u, r in R.items()
        }
    levels = {}
    for name, s in lv.items():
        v = _level(meta, name, s)
        if v:
            levels[name] = v
    out = {"n_utts": len(R), "levels": levels}
    tp = {
        "marked": {
            k: sum(r["oB"][k] for r in R.values()) for k in OUTCOMES + ("tot",)
        }
    }
    for x in UNMARKED:
        tp[x] = {
            k: sum(r["tU"][x][k] for r in R.values()) for k in steer.TIER_KEYS
        }
    out["tier_positions"] = tp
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
    for reading in steer.READINGS:
        rb = {u: recall_of(base[u]["oB"], reading) for u in both}
        d = {u: rb[u] - recall_of(R[u]["oB"], reading) for u in both}
        delta[reading] = _drop(meta, d, rb)

    def hits(rec):
        return rec["oB"]["exact"] + rec["oB"]["neutral_sub"], rec["oB"]["tot"]

    delta["micro_lenient"] = _micro(
        meta, {u: hits(base[u]) for u in both}, {u: hits(R[u]) for u in both}
    )
    bn = [u for u in both if base[u]["oBn"] and R[u]["oBn"]]
    if bn:
        rn = {u: recall_of(base[u]["oBn"], "lenient") for u in bn}
        dn = {u: rn[u] - recall_of(R[u]["oBn"], "lenient") for u in bn}
        delta["notation_lenient"] = _drop(meta, dn, rn, with_rel_ci=False)
    ub = [u for u in both if base[u]["u"]["tot"] and R[u]["u"]["tot"]]
    rbu = {u: u_recall(base[u]["u"]) for u in ub}
    du = {u: rbu[u] - u_recall(R[u]["u"]) for u in ub}
    delta["unmarked"] = _drop(meta, du, rbu)
    delta["micro_unmarked"] = _micro(
        meta,
        {u: (base[u]["u"]["exact"], base[u]["u"]["tot"]) for u in ub},
        {u: (R[u]["u"]["exact"], R[u]["u"]["tot"]) for u in ub},
    )
    un = [
        u
        for u in both
        if u_recall(base[u]["uN"]) is not None
        and u_recall(R[u]["uN"]) is not None
    ]
    if un:
        rn = {u: u_recall(base[u]["uN"]) for u in un}
        dn = {u: rn[u] - u_recall(R[u]["uN"]) for u in un}
        delta["unmarked_notation"] = _drop(meta, dn, rn, with_rel_ci=False)
    spec, prof = {}, {}
    for reading in steer.READINGS:
        bm = {u: recall_of(base[u]["oB"], reading) for u in ub}
        dm = {u: bm[u] - recall_of(R[u]["oB"], reading) for u in ub}
        b = steer.balanced(meta, {"s": {u: dm[u] - du[u] for u in ub}})
        spec[reading] = {
            "value": b[0]["s"],
            "ci": steer.ci(b[1]["s"]),
            "n_utts": b[2],
            "n_groups": b[3],
        }
        b = steer.balanced(meta, {"dm": dm, "bm": bm, "du": du, "bu": rbu})
        rm, ru = b[0]["dm"] / b[0]["bm"], b[0]["du"] / b[0]["bu"]
        drm, dru = b[1]["dm"] / b[1]["bm"], b[1]["du"] / b[1]["bu"]
        ok = bool(np.all(drm > 0))
        prof[reading] = {
            "value": ru / rm if rm > 0 else None,
            "ci": steer.ci(dru / drm) if ok else None,
            "rel_marked": rm,
            "rel_unmarked": ru,
            "n_utts": b[2],
            "n_groups": b[3],
        }
    out["specificity"], out["profile"] = spec, prof
    out["delta"] = delta
    dec = {}
    for o in OUTCOMES:
        d = {
            u: R[u]["oB"][o] / R[u]["oB"]["tot"]
            - base[u]["oB"][o] / base[u]["oB"]["tot"]
            for u in both
        }
        b = steer.balanced(meta, {"d": d})
        dec[o] = {"value": b[0]["d"], "ci": steer.ci(b[1]["d"])}
    out["d_outcome"] = dec
    decu = {}
    for o, name in UOUT.items():
        d = {
            u: R[u]["u"][o] / R[u]["u"]["tot"]
            - base[u]["u"][o] / base[u]["u"]["tot"]
            for u in ub
        }
        b = steer.balanced(meta, {"d": d})
        decu[name] = {"value": b[0]["d"], "ci": steer.ci(b[1]["d"])}
    out["d_outcome_unmarked"] = decu
    for key, field in (("d_intr_B", "intrB"), ("d_intr_B_notC", "intrBnotC")):
        d = {
            u: R[u][field] - base[u][field]
            if R[u].get(field) is not None and base[u].get(field) is not None
            else None
            for u in both
        }
        b = steer.balanced(meta, {"d": d})
        if b:
            out[key] = {
                "value": b[0]["d"],
                "ci": steer.ci(b[1]["d"]),
                "n_utts": b[2],
            }
    if arm.endswith(":C"):
        dc = {
            u: recall_of(base[u]["oC"], "lenient")
            - recall_of(R[u]["oC"], "lenient")
            for u in both
            if R[u].get("oC") and base[u].get("oC")
        }
        b = steer.balanced(meta, {"d": dc})
        if b:
            out["delta_C"] = {
                "value": b[0]["d"],
                "ci": steer.ci(b[1]["d"]),
                "n_utts": b[2],
            }
    return out


def select(summ, complete):
    """The start-block and rank rules, among arms inside the gate."""

    def dval(tag):
        s = summ.get(tag)
        if not s or "delta" not in s or not s["gate"]["in_range"]:
            return None
        return s["delta"]["lenient"]["value"]

    partial = sorted(
        t
        for t in summ
        if t.startswith("set:") and t.endswith(":cum:B") and not complete[t]
    )
    if partial:
        return {"refused": "incomplete arms", "incomplete": partial}
    out = {
        "rule": {
            "saturation": SAT,
            "gate": {"self_per_max": GATE_SELF_PER, "len_ratio": GATE_LEN},
        }
    }
    kstar = {}
    for cons in steer.CONSTRUCTIONS:
        layer = {
            steer.parse_arm(t)["start"]: dval(t)
            for t in summ
            if t.startswith(f"set:{cons}:") and t.endswith(":k15:cum:B")
        }
        cands = {s: v for s, v in layer.items() if v is not None}
        rec = {
            "layer_curve_k15_cum": {str(s): layer[s] for s in sorted(layer)},
            "out_of_range_starts": sorted(
                s for s, v in layer.items() if v is None
            ),
        }
        if cands:
            best = max(cands.values())
            reach = [s for s, v in cands.items() if v >= SAT * best]
            start = max(reach)
            rec["start_star"] = start
            rec["start_earliest"] = min(reach)
            rank = {}
            for t in summ:
                x = steer.parse_arm(t)
                if (
                    x["kind"] == "set"
                    and x["construction"] == cons
                    and x["start"] == start
                    and x["span"] == "cum"
                    and x["target"] == "B"
                ):
                    rank[x["k"]] = dval(t)
            rec["rank_curve"] = {str(k): rank[k] for k in sorted(rank)}
            if all(k in rank for k in range(1, steer.K_MAX + 1)):
                top = rank[steer.K_MAX]
                ok = [
                    k
                    for k, v in rank.items()
                    if v is not None and v >= SAT * top
                ]
                rec["k_star"] = min(ok)
                kstar[cons] = rec["k_star"]
        out[cons] = rec
    if len(kstar) == len(steer.CONSTRUCTIONS):
        m = min(kstar.values())
        out["construction"] = "whitened" if kstar["whitened"] == m else "raw"
    return out


def contrasts(recs, meta):
    out = {}
    for arm in recs:
        if arm == "base":
            continue
        a = steer.parse_arm(arm)
        if a["kind"] == "pair" and a["target"] == "B":
            glob = (
                f"set:{a['construction']}:L{a['start']}:k{steer.K_MAX}:"
                f"{a['span']}:B"
            )
            if glob in recs:
                B, G, P = recs["base"], recs[glob], recs[arm]
                us = [u for u in P if u in G and u in B]

                def dl(X, us=us, B=B):
                    return {
                        u: recall_of(B[u]["oB"], "lenient")
                        - recall_of(X[u]["oB"], "lenient")
                        for u in us
                    }

                b = steer.balanced(meta, {"g": dl(G), "p": dl(P)})
                out[f"PAIR:{arm}"] = {
                    "vs": glob,
                    "ratio": b[0]["p"] / b[0]["g"],
                    "ratio_ci": steer.ci(b[1]["p"] / b[1]["g"]),
                    "diff": b[0]["g"] - b[0]["p"],
                    "diff_ci": steer.ci(b[1]["g"] - b[1]["p"]),
                    "delta_pair": b[0]["p"],
                    "delta_set15": b[0]["g"],
                    "n_utts": b[2],
                    "n_groups": b[3],
                }
        if a["kind"] in ("rand", "pairrand"):
            other = a["partner"]
            if other not in recs:
                continue
            R, P = recs[arm], recs[other]
            d = {
                u: recall_of(R[u]["oB"], "lenient")
                - recall_of(P[u]["oB"], "lenient")
                for u in R
                if u in P
            }
            key = f"F2:{arm}"
            du = {
                u: u_recall(R[u]["u"]) - u_recall(P[u]["u"])
                for u in R
                if u in P and R[u]["u"]["tot"]
            }
            bu = steer.balanced(meta, {"d": du})
            if bu:
                out[f"F2U:{arm}"] = {
                    "vs": other,
                    "value": bu[0]["d"],
                    "ci": steer.ci(bu[1]["d"]),
                    "n_utts": bu[2],
                    "n_groups": bu[3],
                }
        elif a["kind"] in ("set", "pair") and a["target"] == "C":
            other = arm[:-1] + "B"
            if other not in recs:
                continue
            R, P = recs[arm], recs[other]
            d = {
                u: P[u]["intrBnotC"] - R[u]["intrBnotC"]
                for u in R
                if u in P
                and R[u].get("intrBnotC") is not None
                and P[u].get("intrBnotC") is not None
            }
            key = f"F3:{arm}"
        else:
            continue
        b = steer.balanced(meta, {"d": d})
        if b:
            out[key] = {
                "vs": other,
                "value": b[0]["d"],
                "ci": steer.ci(b[1]["d"]),
                "n_utts": b[2],
                "n_groups": b[3],
            }
    return out


def _score_chunk(chunk):
    return dict(score(chunk, _G["rows"], _G["M"], _G["Mn"]))


def _summarize(arm):
    return arm, summarize_arm(arm, _G["recs"], _G["meta"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("powsm", "xeus"))
    ap.add_argument("--tier", required=True, choices=steer.TIERS)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"

    targeted = steer.load_items(a.tier)
    rows = load_rows(a.model, a.tier)
    check_displacement(rows)
    have = {u for (u, _) in rows}
    stray = have - {it["utt"] for it in targeted}
    if stray:
        raise SystemExit(f"{len(stray)} decoded utterances are not items.")
    items = [it for it in targeted if it["utt"] in have]
    if any((it["utt"], "base") not in rows for it in items):
        raise SystemExit("Some utterances have no base decode.")
    meta = {it["utt"]: (it["lang"], it["group"]) for it in items}
    _G.update(
        rows=rows, M=steer.load_marked(), Mn=steer.load_marked("notation")
    )
    ctx = multiprocessing.get_context("fork")
    n = max(1, a.workers * 4)
    recs = collections.defaultdict(dict)
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        for part in ex.map(_score_chunk, [items[i::n] for i in range(n)]):
            for arm, d in part.items():
                recs[arm].update(d)
    _G.update(recs=recs, meta=meta)
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        summ = dict(ex.map(_summarize, sorted(recs)))
    n_b = len(targeted)
    n_c = sum(1 for it in targeted if it["target_C"])
    complete = {
        arm: len(recs[arm]) == (n_c if arm.endswith(":C") else n_b)
        for arm in recs
    }
    res = {
        "model": a.model,
        "tier": a.tier,
        "n_items_scored": len(items),
        "boot": {"draws": steer.BOOT, "seed": steer.BOOT_SEED},
        "coverage": {
            "n_targeted": n_b,
            "n_with_control": n_c,
            "incomplete_arms": sorted(
                t for t, ok in complete.items() if not ok
            ),
        },
        "arms": summ,
        "contrasts": contrasts(recs, meta),
    }
    if a.tier == "select":
        res["selection"] = select(summ, complete)
    out = paths.results("3_subspace") / f"steer_{a.model}_{a.tier}.json"
    paths.write_json(out, res)
    b = summ["base"]["levels"]["recall_lenient"]
    print(f"{a.model} {a.tier}: {len(items)} items, {len(summ)} arms -> {out}")
    print(f"  base recall {b['value']:.3f}")
    for arm, s in summ.items():
        if arm != "base":
            d = s["delta"]["lenient"]
            print(
                f"  {arm:34s} {d['value']:+.3f} "
                f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] "
                f"unmarked {s['delta']['unmarked']['value']:+.3f}"
            )
    if "selection" in res:
        print("  selection:", res["selection"])


if __name__ == "__main__":
    main()
