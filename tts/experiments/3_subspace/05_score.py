"""Scores the steering generations: unshared and shared recall, drops, controls.

Usage:
  python tts/experiments/3_subspace/05_score.py [--scope headline|excluded]

Reads ``work/tts/3_subspace/{items.jsonl,unshared_sets.json}``, the
generations and their transcripts. The unit is one generation (utterance and
seed), paired with ``base`` at the same seed; a unit is kept when ``base`` has
a transcript at that seed.

Writes ``results/steering_tts.json`` (every target but Korean, Zulu,
Kinyarwanda and Vietnamese) or, with ``--scope excluded``,
``results/steering_tts_excluded.json`` (those four targets): per arm
``levels``, ``delta``, ``gate``, ``d_outcome``, ``d_intr_B``, ``delta_C``, ...,
and ``contrasts``.
"""

import argparse
import collections
import concurrent.futures
import multiprocessing
import os
import pathlib
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np
from phonint_tts import paths as tpaths
from phonint_tts import steering

from phonint import paths

SECTION = "3_subspace"
_G = {}


def unit_key(utt, seed):
    return f"{utt}#s{seed}"


def load_sets():
    d = paths.read_json(tpaths.work(SECTION, "unshared_sets.json"))
    return {
        "unshared": {k: frozenset(v) for k, v in d["unshared"].items()},
        "inv": {k: frozenset(v) for k, v in d["inv"].items()},
    }


def load_rows(arms):
    d = tpaths.work(SECTION)
    dec = {}
    for f in sorted((d / "generations").glob("*.jsonl")):
        for r in paths.read_jsonl(f):
            dec[r["name"]] = r
    asr = {}
    for f in sorted((d / "transcripts").glob("*.jsonl")):
        for r in paths.read_jsonl(f):
            asr[r["name"]] = r["phones"]
    got = [(r, asr.get(n)) for n, r in sorted(dec.items()) if r["arm"] in arms]
    unmeasurable = collections.Counter(
        r["arm"] for r, ph in got if n_missing(r, ph, asr)
    )
    kept = [(r, ph) for r, ph in got if ph is not None]
    return kept, unmeasurable, list(dec.values())


def n_missing(r, ph, asr):
    return ph is None and r["name"] in asr


def _score(chunk):
    return dict(steering.score(chunk, _G["rows"], _G["sets"]))


def _summarize(arm):
    return arm, steering.summarize(arm, _G["recs"], _G["meta"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scope", default="headline", choices=steering.SCOPES)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    arms = steering.SCOPE_ARMS[a.scope]
    items = steering.scoped(
        paths.read_jsonl(tpaths.work(SECTION, "items.jsonl")), a.scope
    )
    by_utt = {it["utt"]: it for it in items}
    rows, seeds_of, hit_max = {}, collections.defaultdict(set), {}
    got, unmeasurable, _ = load_rows(arms)
    for r, ph in got:
        it = by_utt.get(r["utt"])
        if it is None or r["seed"] not in steering.ARMS[r["arm"]]["seeds"]:
            continue
        key = (unit_key(r["utt"], r["seed"]), r["arm"])
        rows[key] = ph
        hit_max[key] = r["hit_max"]
        seeds_of[(r["utt"], r["arm"])].add(r["seed"])
    units, meta = [], {}
    for it in items:
        for s in sorted(seeds_of.get((it["utt"], "base"), ())):
            u = dict(it, utt=unit_key(it["utt"], s), group=it["utt"])
            units.append(u)
            meta[u["utt"]] = (it["lang"], it["utt"])
    rows = {k: v for k, v in rows.items() if k[0] in meta}

    ctx = multiprocessing.get_context("fork")
    _G.update(rows=rows, sets=load_sets())
    n = max(1, a.workers * 4)
    recs = collections.defaultdict(dict)
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        for part in ex.map(_score, [units[i::n] for i in range(n)]):
            for arm, d in part.items():
                recs[arm].update(d)
    _G.update(recs=recs, meta=meta)
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        summ = dict(ex.map(_summarize, sorted(recs)))
    for arm, R in recs.items():
        summ[arm]["hit_max_share"] = float(
            np.mean([hit_max[(u, arm)] for u in R])
        )
        summ[arm]["unmeasurable"] = unmeasurable.get(arm, 0)
        summ[arm]["expected_units"] = sum(
            1 for it in items if steering.due(arm, it)
        ) * len(steering.ARMS[arm]["seeds"])
    out = {
        "model": "cv3",
        "scope": a.scope,
        "excluded_targets": sorted(steering.EXCLUDED),
        "blocks": list(steering.BLOCKS),
        "rank": steering.RANK,
        "n_items": len({u.split("#s")[0] for u in meta}),
        "n_units": len(units),
        "boot": {"draws": steering.BOOT, "seed": steering.BOOT_SEED},
        "arms": {arm: summ[arm] for arm in arms if arm in summ},
        "contrasts": steering.contrasts(recs, meta),
    }
    name = "steering_tts" + ("" if a.scope == "headline" else f"_{a.scope}")
    p = paths.write_json(tpaths.results(SECTION) / f"{name}.json", out)
    for arm, s in out["arms"].items():
        if "delta" in s:
            d, sh = s["delta"]["lenient"], s["delta"]["shared"]
            print(
                f"{arm:9s} unshared Δ {d['value']:.3f} "
                f"[{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]  shared Δ "
                f"{sh['value']:.3f}  n {d['n_units']}"
            )
    print(f"-> {p}")


if __name__ == "__main__":
    main()
