"""Scores Whisper's word error rate on SwitchLingua, span alone vs in context.

Usage:
  python experiments/3_subspace/22_whisper_wer_score.py

Reads ``work/subspace/whisper_wer/switchlingua/{items,decodes}.jsonl`` and
writes ``results/whisper_wer_switchlingua.json``. SEP scores each span's own
decode; TOG aligns the whole decode to the whole reference and charges each
error to a span (`phonint.wer.read_off`). WER is the sum of word errors over
the sum of reference words; delta is TOG minus SEP, paired on the recording.
Intervals are 95% bootstraps over recordings.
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

DEFINITIONS = {
    "wer": "sum of word errors / sum of reference words over the recordings "
    "of the cell, lower is better; value, 95% bootstrap ci over "
    "recordings, n recordings",
    "sep": "each span decoded alone; whole = both spans' errors",
    "tog": "the whole recording decoded once; each span's stretch by word "
    "alignment of the whole transcript to the whole reference",
    "delta": "tog - sep on the same recordings (paired)",
    "picked_language": "recordings whose tog decode picks English or the "
    "partner language; picked_span / other_span: delta of the span in / not "
    "in the picked language; other_minus_picked: mean over recordings of the "
    "difference of the two spans' delta rates; other_span_empty: recordings "
    "whose tog transcript has no word on the other span",
}


def score(r, dec):
    refs = [wer.norm(" ".join(s["ref"])) for s in r["spans"]]
    tog = dec[r["key"]]
    parts = wer.read_off(wer.norm(tog["text"]), refs)
    spans = []
    for i, (s, ref) in enumerate(zip(r["spans"], refs, strict=True)):
        ((e_sep, _),) = wer.read_off(
            wer.norm(dec[f"{r['key']}__{i}"]["text"]), [ref]
        )
        spans.append(
            {
                "role": "en" if s["lang"] == "en" else "partner",
                "n": len(ref),
                "sep": e_sep,
                "tog": parts[i][0],
                "tog_hyp": parts[i][1],
            }
        )
    lang = tog["language"]
    partner = r["pair"].split("-")[0]
    picked = {"en": "en", partner: "partner"}.get(lang)
    return {"key": r["key"], "language": lang, "picked": picked, "spans": spans}


def cells(rows):
    out = {}
    for scope in ("whole", "en", "partner"):

        def get(r, c, scope=scope):
            xs = [x for x in r["spans"] if scope in ("whole", x["role"])]
            return sum(x[c] for x in xs), sum(x["n"] for x in xs)

        out[scope] = {
            c: stats.boot_rel([(r["key"], *get(r, c)) for r in rows])
            for c in ("sep", "tog")
        }
        out[scope]["delta"] = stats.boot_rel(
            [
                (
                    r["key"],
                    get(r, "tog")[0] - get(r, "sep")[0],
                    get(r, "sep")[1],
                )
                for r in rows
            ]
        )
    return out


def picked_language(rows):
    sub = [r for r in rows if r["picked"]]
    on_picked, on_other, diff, empty = [], [], [], 0
    for r in sub:
        p = next(x for x in r["spans"] if x["role"] == r["picked"])
        o = next(x for x in r["spans"] if x["role"] != r["picked"])
        on_picked.append((r["key"], p["tog"] - p["sep"], p["n"]))
        on_other.append((r["key"], o["tog"] - o["sep"], o["n"]))
        diff.append(
            (
                r["key"],
                (o["tog"] - o["sep"]) / o["n"] - (p["tog"] - p["sep"]) / p["n"],
            )
        )
        empty += not o["tog_hyp"]
    third = collections.Counter(r["language"] for r in rows if not r["picked"])
    return {
        "picked": {
            k: sum(r["picked"] == k for r in rows) for k in ("en", "partner")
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

    d = paths.work("subspace", "whisper_wer", "switchlingua")
    items = paths.read_jsonl(d / "items.jsonl")
    dec = {r["clip"]: r for r in paths.read_jsonl(d / "decodes.jsonl")}
    want = [r["key"] for r in items]
    want += [f"{r['key']}__{i}" for r in items for i in range(len(r["spans"]))]
    missing = [c for c in want if c not in dec]
    if missing:
        raise SystemExit(f"{len(missing)} clips not decoded, e.g. {missing[0]}")
    rows = [score(r, dec) for r in items]
    res = {
        "model": wer.MODEL,
        "n_recordings": len(rows),
        "definitions": DEFINITIONS,
        "wer": cells(rows),
        "picked_language": picked_language(rows),
    }
    res = stats.resolve(res, a.workers)
    wer.assert_no_text(
        json.dumps(res, ensure_ascii=False),
        [s["ref"] for r in items for s in r["spans"]]
        + [[w for s in r["spans"] for w in s["ref"]] for r in items],
    )
    out = paths.results("3_subspace") / "whisper_wer_switchlingua.json"
    paths.write_json(out, res)
    w, p = res["wer"]["whole"], res["picked_language"]
    print(
        f"WER sep {w['sep']['value']:.3f} tog {w['tog']['value']:.3f} "
        f"delta {w['delta']['value']:+.3f} {w['delta']['ci']}\n"
        f"picked span {p['picked_span']['value']:+.3f}, other span "
        f"{p['other_span']['value']:+.3f} (n {p['n']}, third language "
        f"{p['n_third_language']}) -> {out}"
    )


if __name__ == "__main__":
    main()
