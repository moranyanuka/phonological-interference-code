"""Scores Whisper's language token and transcripts under each edit.

Usage:
  python experiments/3_subspace/12_whisper_steer_score.py --tier select \
      --readout token --n-per-lang 16
  python experiments/3_subspace/12_whisper_steer_score.py --tier report \
      --readout text

Per utterance, then balanced (mean within language, then over the 14
languages), with 95% bootstrap intervals over speaker groups within language:

  pB, pA      Whisper's language-token probability on the item's target B,
              and on its language A (0..1). ``pT``: on the arm's own target.
  topB, topA  1 when the most probable language token is B, or A.
  *_rel       with Urdu's probability added when the language is Hindi.
  LB, LA      (text) the `lingua` identifier's confidence that the free
              transcript is in B, or A; an empty transcript scores 0.
  *_forced    the same on the transcript decoded with A's token given.
  wer, cer    (text) word and character error rate of the free transcript
              against A's spelling; ``wer_forced``, ``cer_forced``.
  empty       (text) 1 when the free transcript is empty.
  repetitive  (text) 1 when its compression ratio exceeds 2.4.

Writes ``results/whisper_steer_<tier>_<readout>.json``: ``arms.<arm>.levels``
(``base`` and ``arm``) and ``arms.<arm>.delta.<q>`` (arm minus base, paired);
``contrasts`` (one arm's delta minus another's, paired); on the development
tier ``selection``: the latest start block whose rank-15 edit raises pB by at
least 0.9 of the largest rise, and the smallest rank reaching 0.9 of rank 15.
"""

import argparse
import collections
import concurrent.futures
import math
import multiprocessing
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import steer
from phonint import wer

SAT = 0.9
REPETITIVE = 2.4
TOKEN_Q = ("pB", "pA", "pT", "topB", "topA", "pB_rel", "pA_rel")
TEXT_Q = ("LB", "LA", "LB_rel", "LA_rel", "LB_forced", "LA_forced")
TEXT_Q += ("wer", "cer", "wer_forced", "cer_forced", "empty", "repetitive")
_DET = {}


def text_lang(text, codes):
    if not wer.norm(text):
        return dict.fromkeys(codes, 0.0)
    if "d" not in _DET:
        import lingua

        _DET["d"] = lingua.LanguageDetectorBuilder.from_all_languages().build()
    vals = {
        v.language.iso_code_639_1.name.lower(): float(v.value)
        for v in _DET["d"].compute_language_confidence_values(text)
    }
    return {c: vals.get(c, 0.0) for c in codes}


def error_rate(hyp_text, ref_text, unit):
    ref, hyp = wer.norm(ref_text), wer.norm(hyp_text)
    if unit == "char":
        ref, hyp = list("".join(ref)), list("".join(hyp))
    if not ref:
        raise ValueError(f"Empty reference {ref_text!r}.")
    return sum(1 for c in wer.align(hyp, ref) if c[0] != "ok") / len(ref)


def with_ur(probs, code):
    return probs[code] + (probs["ur"] if code == "hi" else 0.0)


def features(job):
    row, it = job
    lp, a, b, t = (
        row["lang_probs"],
        it["code"],
        it["code_B"],
        row["target_code"],
    )
    f = {
        "_lp": lp,
        "_t": t,
        "pB": lp[b],
        "pA": lp[a],
        "pT": lp[t] if t else float("nan"),
        "topB": float(row["lang_top"]["code"] == b),
        "topA": float(row["lang_top"]["code"] == a),
        "pB_rel": with_ur(lp, b),
        "pA_rel": with_ur(lp, a),
    }
    if row["readout"] == "text":
        codes = sorted({a, b, "ur"})
        fr, fo = row["free"]["text"], row["forced"]["text"]
        lf, lo = text_lang(fr, codes), text_lang(fo, codes)
        f.update(
            {
                "LB": lf[b],
                "LA": lf[a],
                "LB_rel": with_ur(lf, b),
                "LA_rel": with_ur(lf, a),
                "LB_forced": lo[b],
                "LA_forced": lo[a],
                "wer": error_rate(fr, it["text"], "word"),
                "cer": error_rate(fr, it["text"], "char"),
                "wer_forced": error_rate(fo, it["text"], "word"),
                "cer_forced": error_rate(fo, it["text"], "char"),
                "empty": float(not wer.norm(fr)),
                "repetitive": float(
                    row["free"]["compression_ratio"] > REPETITIVE
                ),
            }
        )
    return row["utt"], row["arm"], f


def balanced(meta, series):
    return steer.balanced(meta, series, add=sum)


def summarize(arm, F, base, meta, qs):
    utts = sorted(u for u in F[arm] if u in base)
    by_q = collections.defaultdict(dict)
    for q in qs:
        vals = {u: F[arm][u][q] for u in utts}
        if not any(math.isfinite(v) for v in vals.values()):
            continue
        if q == "pT":
            bq = {
                u: base[u]["_lp"][F[arm][u]["_t"]]
                if F[arm][u]["_t"]
                else float("nan")
                for u in utts
            }
        else:
            bq = {u: base[u][q] for u in utts}
        by_q[q] = {
            f"a_{q}": vals,
            f"b_{q}": bq,
            f"d_{q}": {u: vals[u] - bq[u] for u in utts},
        }
    out = {"levels": {}, "delta": {}}
    for q, ss in by_q.items():
        b = balanced(meta, ss)
        if not b:
            continue
        pt, dr, n, g, nl = b
        out["levels"][q] = {"base": pt[f"b_{q}"], "arm": pt[f"a_{q}"]}
        out["delta"][q] = {"value": pt[f"d_{q}"], "ci": steer.ci(dr[f"d_{q}"])}
        if q in ("pB", "LB"):
            out["n_utts"], out["n_groups"], out["n_langs"] = n, g, nl
    return out


def contrast(a1, a2, F, base, meta, qs):
    utts = sorted(set(F[a1]) & set(F[a2]) & set(base))
    series = {
        q: {
            u: (F[a1][u][q] - base[u][q]) - (F[a2][u][q] - base[u][q])
            for u in utts
        }
        for q in qs
    }
    b = balanced(meta, series)
    if not b:
        return None
    pt, dr, n, g, _ = b
    return {
        q: {"value": pt[q], "ci": steer.ci(dr[q]), "n_utts": n, "n_groups": g}
        for q in qs
    }


def select(summ, complete):
    def dval(tag):
        s = summ.get(tag)
        return s["delta"]["pB"]["value"] if s and "pB" in s["delta"] else None

    partial = sorted(
        t
        for t in summ
        if t.startswith("set:") and t.endswith(":cum:B") and not complete[t]
    )
    if partial:
        return {"refused": "incomplete arms", "incomplete": partial}
    out = {"rule": {"quantity": "delta pB", "saturation": SAT}}
    kstar = {}
    for cons in steer.CONSTRUCTIONS:
        layer = {
            steer.parse_arm(t)["start"]: dval(t)
            for t in summ
            if t.startswith(f"set:{cons}:") and t.endswith(":k15:cum:B")
        }
        rec = {"layer_curve_k15_cum": {str(s): layer[s] for s in sorted(layer)}}
        out[cons] = rec
        if not layer or max(layer.values()) <= 0:
            continue
        best = max(layer.values())
        reach = [s for s, v in layer.items() if v >= SAT * best]
        start = max(reach)
        rec["start_star"], rec["start_earliest"] = start, min(reach)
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
        top = rank.get(steer.K_MAX)
        if len(rank) == steer.K_MAX and top and top > 0:
            rec["k_star"] = min(k for k, v in rank.items() if v >= SAT * top)
            kstar[cons] = rec["k_star"]
    if len(kstar) == len(steer.CONSTRUCTIONS):
        m = min(kstar.values())
        out["construction"] = "whitened" if kstar["whitened"] == m else "raw"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", required=True, choices=steer.TIERS)
    ap.add_argument("--readout", required=True, choices=("token", "text"))
    ap.add_argument("--n-per-lang", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"

    all_items = paths.read_jsonl(
        paths.work(steer.SECTION, "whisper_items.jsonl")
    )
    items = {it["utt"]: it for it in all_items if it["tier"] == a.tier}
    expected = set(items)
    if a.n_per_lang is not None:
        seen = collections.Counter()
        expected = set()
        for it in sorted(items.values(), key=lambda x: (x["lang"], x["order"])):
            if seen[it["lang"]] < a.n_per_lang:
                expected.add(it["utt"])
                seen[it["lang"]] += 1
    d = paths.work(
        steer.SECTION, "whisper_decodes", f"{a.tier}_{a.readout}", make=False
    )
    rows = {}
    for f in sorted(d.glob("shard*.jsonl")):
        for r in paths.read_jsonl(f):
            rows.setdefault((r["utt"], r["arm"]), r)
    if not rows or any(u not in expected for u, _ in rows):
        raise SystemExit("Decodes are missing or outside the item set.")
    meta = {u: (it["lang"], it["group"]) for u, it in items.items()}
    qs = TOKEN_Q + (TEXT_Q if a.readout == "text" else ())
    jobs = [(r, items[u]) for (u, _), r in sorted(rows.items())]
    F = collections.defaultdict(dict)
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        for u, arm, f in ex.map(features, jobs, chunksize=64):
            F[arm][u] = f
    base = F["base"]
    if set(base) != expected:
        raise SystemExit("Some items have no base decode.")
    summ, complete = {}, {}
    for arm in sorted(F):
        if arm == "base":
            continue
        x = steer.parse_arm(arm)
        want = expected
        if x["kind"] in ("set", "pair") and x["target"] == "C":
            want = {u for u in expected if items[u]["target_C"]}
        summ[arm] = summarize(arm, F, base, meta, qs)
        complete[arm] = summ[arm]["complete"] = want <= set(F[arm])
    contr = {}
    for arm in summ:
        x = steer.parse_arm(arm)
        if x["kind"] == "set" and x["target"] == "B" and x["span"] == "cum":
            pre = f"{x['construction']}:L{x['start']}:k{x['k']}:cum"
            others = (f"rand:{pre}:s1", f"rand:{pre}:s2")
            others += (f"set:{pre}:C", f"erase:{pre}")
            cq = [q for q in ("pB", "pA", "LB", "LA") if q in qs]
        elif x["kind"] == "pair" and x["target"] == "B":
            others = (
                arm[:-1] + "C",
                arm.replace("pair:", "pairrand:")[:-1] + "s1",
            )
            cq = [q for q in ("pB", "LB") if q in qs]
        else:
            continue
        for other in others:
            if other in F:
                c = contrast(arm, other, F, base, meta, cq)
                if c:
                    contr[f"{arm} - {other}"] = c
    out = {
        "tier": a.tier,
        "readout": a.readout,
        "n_base_utts": len(base),
        "boot": {"draws": steer.BOOT, "seed": steer.BOOT_SEED},
        "arms": summ,
        "contrasts": contr,
    }
    if a.tier == "select" and a.readout == "token":
        out["selection"] = select(summ, complete)
    p = paths.results("3_subspace") / f"whisper_steer_{a.tier}_{a.readout}.json"
    paths.write_json(p, out)
    print(f"{p}: {len(summ)} arms over {len(base)} utterances")
    for cons in steer.CONSTRUCTIONS:
        s = out.get("selection", {}).get(cons, {})
        if s:
            print(f"  {cons}: start {s.get('start_star')}, k {s.get('k_star')}")


if __name__ == "__main__":
    main()
