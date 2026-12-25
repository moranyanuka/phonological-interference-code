"""Scores Whisper's word error rate on Spliced FLEURS, same vs other language.

Usage:
  python experiments/3_subspace/24_whisper_wer_splice_score.py

Reads ``work/subspace/whisper_wer/splice/{items,decodes}.jsonl`` and writes
``results/whisper_wer_splice.json``. Each half ``a`` (first) and ``b``
(second) is scored beside another speaker of its own language (``same``, the
SEP condition on this set) and beside the other language (``tog``); its stretch
of each clip's transcript is read off by word alignment. WER pools word errors
over reference words of the scored halves; delta is tog minus same, paired on
the clip. Intervals are 95% bootstraps over clips.
"""

import argparse
import collections
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import stats
from phonint import wer

HALVES = ("a", "b")
DEFINITIONS = {
    "wer": "sum of word errors / sum of reference words over the scored "
    "halves of the clips in the cell, lower is better; value, 95% bootstrap "
    "ci over clips, n clips",
    "same": "the half spliced next to another speaker of its own language",
    "tog": "the half spliced next to the other language (the clip a | b)",
    "delta": "tog - same on the same clips (paired)",
    "by_position": "first = half a only, second = half b only",
    "picked_language": "clips whose tog decode picks the language of a or b; "
    "picked_span / other_span: delta of the half in / not in the picked "
    "language; other_minus_picked: mean over clips of the difference of the "
    "two halves' delta rates; other_span_empty: clips whose tog transcript "
    "has no word on the other half",
}


def score(u, dec):
    halves = {h: {"code": u["halves"][h]["code"]} for h in HALVES}
    for name, clip in u["clips"].items():
        refs = [
            wer.norm(" ".join(u["halves"][s]["words"])) for s in clip["spans"]
        ]
        got = wer.read_off(wer.norm(dec[f"{u['uid']}__{name}"]["text"]), refs)
        cond = "tog" if name == "tog" else "same"
        for s, ref, (e, hyp) in zip(clip["spans"], refs, got, strict=True):
            if s in clip["scored"]:
                halves[s].update({"n": len(ref), cond: e, f"{cond}_hyp": hyp})
    lang = dec[f"{u['uid']}__tog"]["language"]
    picked = {u["code_b"]: "b", u["code_a"]: "a"}.get(lang)
    return {
        "uid": u["uid"],
        "codes": (u["code_a"], u["code_b"]),
        "language": lang,
        "picked": picked,
        "halves": halves,
    }


def pooled(rows, sel=HALVES):
    def tri(r, num):
        xs = [r["halves"][h] for h in sel]
        return sum(num(x) for x in xs), sum(x["n"] for x in xs)

    out = {
        c: stats.boot_rel(
            [(r["uid"], *tri(r, lambda x, c=c: x[c])) for r in rows]
        )
        for c in ("same", "tog")
    }
    out["delta"] = stats.boot_rel(
        [(r["uid"], *tri(r, lambda x: x["tog"] - x["same"])) for r in rows]
    )
    return out


def picked_language(rows):
    sub = [r for r in rows if r["picked"]]
    on_picked, on_other, diff, empty = [], [], [], 0
    for r in sub:
        p = r["halves"][r["picked"]]
        o = r["halves"]["b" if r["picked"] == "a" else "a"]
        on_picked.append((r["uid"], p["tog"] - p["same"], p["n"]))
        on_other.append((r["uid"], o["tog"] - o["same"], o["n"]))
        diff.append(
            (
                r["uid"],
                (o["tog"] - o["same"]) / o["n"]
                - (p["tog"] - p["same"]) / p["n"],
            )
        )
        empty += not o["tog_hyp"]
    third = collections.Counter(r["language"] for r in rows if not r["picked"])
    return {
        "picked": {
            k: sum(r["picked"] == h for r in rows)
            for k, h in (("first", "a"), ("second", "b"))
        },
        "n": len(sub),
        "n_third_language": len(rows) - len(sub),
        "third_language": dict(third.most_common()),
        "picked_span": stats.boot_rel(on_picked),
        "other_span": stats.boot_rel(on_other),
        "other_minus_picked": stats.boot(diff),
        "other_span_empty": empty,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    wer.self_test()

    d = paths.work("subspace", "whisper_wer", "splice")
    items = paths.read_jsonl(d / "items.jsonl")
    dec = {r["clip"]: r for r in paths.read_jsonl(d / "decodes.jsonl")}
    missing = [
        f"{u['uid']}__{c}"
        for u in items
        for c in u["clips"]
        if f"{u['uid']}__{c}" not in dec
    ]
    if missing:
        raise SystemExit(f"{len(missing)} clips not decoded, e.g. {missing[0]}")
    rows = [score(u, dec) for u in items]
    pairs = collections.defaultdict(list)
    for r in rows:
        pairs["-".join(sorted(r["codes"]))].append(r)
    res = {
        "model": wer.MODEL,
        "n_clips": len(rows),
        "definitions": DEFINITIONS,
        "wer": pooled(rows),
        "by_position": {
            "first": pooled(rows, ("a",)),
            "second": pooled(rows, ("b",)),
        },
        "with_english": pooled([r for r in rows if "en" in r["codes"]]),
        "without_english": pooled([r for r in rows if "en" not in r["codes"]]),
        "per_pair": {p: pooled(rs) for p, rs in sorted(pairs.items())},
        "picked_language": picked_language(rows),
    }
    res = stats.resolve(res, a.workers)
    wer.assert_no_text(
        json.dumps(res, ensure_ascii=False),
        [h["words"] for u in items for h in u["halves"].values()],
    )
    out = paths.results("3_subspace") / "whisper_wer_splice.json"
    paths.write_json(out, res)
    w, p = res["wer"], res["picked_language"]
    print(
        f"WER same {w['same']['value']:.3f} tog {w['tog']['value']:.3f} "
        f"delta {w['delta']['value']:+.3f} {w['delta']['ci']}\n"
        f"picked span {p['picked_span']['value']:+.3f}, other span "
        f"{p['other_span']['value']:+.3f} (n {p['n']}, third language "
        f"{p['n_third_language']}, other span empty {p['other_span_empty']})"
        f" -> {out}"
    )


if __name__ == "__main__":
    main()
