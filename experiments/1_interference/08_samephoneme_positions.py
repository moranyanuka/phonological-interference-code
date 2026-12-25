"""Every reference position by phoneme, before and after the other language.

Usage:
  python experiments/1_interference/08_samephoneme_positions.py --set spliced
  python experiments/1_interference/08_samephoneme_positions.py --set steer

Whether a phoneme is unshared depends on the pair: English /ɪ/ is unshared
next to Spanish and shared next to German. This script writes one row per
reference position, with its folded phoneme, its tier (``unshared``, ``shared``
or ``rare``) and whether the transcript reproduces it exactly, in the two
conditions `09_samephoneme_fit.py` compares.

  spliced  Spliced FLEURS (``same`` before, ``tog`` after; ``sep`` kept),
           unshared sets and fold of `05_score_spliced.py`. A cell's decode
           with an unmeasurable half is skipped; ``n`` counts the decodes
           kept (four seeds for the TTS).
  steer    the steering experiment (the unedited ``base`` before, the edit
           toward B after), test tier, marked sets and fold of
           `3_subspace/06_score.py`. The TTS's generations are read at seeds
           0..3, each paired with ``base`` at its seed, without Korean, Zulu,
           Kinyarwanda and Vietnamese targets.

Reads the recognizers' stored decodes and, for the TTS, its stored
transcripts under ``work/tts``. Each span's rows are checked against the
scorer's tier counts. Writes ``work/interference/samephoneme/<set>_<model>
.jsonl``.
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

from phonint import paths
from phonint import phones
from phonint import recall
from phonint import steer
from phonint import subspace
from phonint.data import spliced_fleurs

SECTION = "interference"
SPLICED_MODELS = ("xeus", "powsm", "powsm_att", "tts")
STEER_MODELS = ("powsm", "xeus", "tts")
TTS_SEEDS = (0, 1, 2, 3)
TTS_EXCLUDED = frozenset({"ko_kr", "zu_za", "rw", "vi_vn"})
TTS_EDIT = "toward_B"
TIER = {"unshared": "unshared", "marked": "unshared"}
_G = {}


def out_path(kind, model):
    return paths.work(SECTION, "samephoneme", f"{kind}_{model}.jsonl")


def is_notation(p, inv_b):
    """Whether some phoneme of B differs from ``p`` only in its marks."""
    b = phones.base_fold(p)
    return any(phones.base_fold(q) == b for q in inv_b)


def spliced_positions(gold, hyp, spec, lang, partner):
    """Returns ``[(phone, tier, exact)]``, checked against `recall`."""
    unshared, inv_b = spec["unshared"][lang], spec["inventory"][partner]
    realized, _ = phones.columns(list(gold), phones.merge_hyp(list(hyp)))
    out = []
    for g, r in zip(gold, realized, strict=True):
        gf = recall.fold(g)
        if gf in unshared:
            t = "unshared"
        else:
            t = "shared" if gf in inv_b else "rare"
        out.append((gf, t, int(r is not None and recall.fold(r) == gf)))
    c, _, _ = recall.span_tiers(
        tuple(gold), tuple(hyp), unshared, inv_b, spec["unshared"][partner]
    )
    check(out, c, ("unshared", "shared", "rare"))
    return out


def check(pos, counts, tiers):
    for t in tiers:
        n = sum(1 for _, tt, _ in pos if tt == t)
        e = sum(x for _, tt, x in pos if tt == t)
        if (n, e) != (counts[t]["tot"], counts[t]["exact"]):
            raise SystemExit(f"Tier {t}: {e}/{n} here, scorer {counts[t]}.")


def tts_spliced_store():
    p = paths.work("tts", "spliced", "transcripts.jsonl", make=False)
    return {r["name"]: r["phones"] for r in paths.read_jsonl(p)}


def tts_key(h, src, seed):
    if src is None:
        return f"sep__{h['key']}_s{seed}"
    i = [x["key"] for x in src].index(h["key"])
    return f"two__{spliced_fleurs.whole_key(src)}_s{seed}__{i}"


def cell_reps(model, store, clip, cell):
    """Returns ``[{side: hyp}]``, one per decode, None for a missing half."""
    if model != "tts":
        return [
            {
                s: hyp
                for s, _, hyp in spliced_fleurs.transcripts(store, clip, cell)
            }
        ]
    return [
        {
            s: store.get(tts_key(h, src, seed))
            for s, h, src in spliced_fleurs.cell_inputs(clip, cell)
        }
        for seed in TTS_SEEDS
    ]


def spliced_rows(model):
    cs, spec = spliced_fleurs.clips(), spliced_fleurs.unshared()
    if model == "tts":
        store = tts_spliced_store()
    else:
        store = spliced_fleurs.decodes(model)
    out = []
    for uid, c in cs.items():
        s = spec[spliced_fleurs.pair_key(c["lang_a"], c["lang_b"])]
        reps = {
            cell: [
                r
                for r in cell_reps(model, store, c, cell)
                if all(v is not None for v in r.values())
            ]
            for cell in spliced_fleurs.CELLS
        }
        for side in spliced_fleurs.SIDES:
            h = c["halves"][side]
            a, b = h["lang"], spliced_fleurs.partner(c, side)
            ref, hit, n = None, {}, {}
            for cell in spliced_fleurs.CELLS:
                n[cell] = len(reps[cell])
                hit[cell] = [0] * len(h["phones"])
                for r in reps[cell]:
                    pos = spliced_positions(h["phones"], r[side], s, a, b)
                    if ref is None:
                        ref = [x[:2] for x in pos]
                    for i, x in enumerate(pos):
                        hit[cell][i] += x[2]
            if ref is None:
                continue
            inv_b = s["inventory"][b]
            for i, (p, t) in enumerate(ref):
                out.append(
                    {
                        "unit": uid,
                        "side": side,
                        "A": a,
                        "B": b,
                        "i": i,
                        "p": p,
                        "tier": t,
                        "notation": t == "unshared" and is_notation(p, inv_b),
                        "hit": {k: v[i] for k, v in hit.items()},
                        "n": n,
                    }
                )
    return out


def steer_decodes(model):
    rows = {}
    d = paths.work(steer.SECTION, "decodes", f"{model}_report", make=False)
    for f in sorted(d.glob("shard*.jsonl")):
        for r in paths.read_jsonl(f):
            rows.setdefault((r["utt"], r["arm"]), r["phones"])
    return rows


def _steer_chunk(items):
    marked, inv = _G["marked"], _G["inv"]
    rows, edit_arm, tts = _G["rows"], _G["arm"], _G["tts"]
    out = []
    for it in items:
        a, b = it["lang"], it["target_B"]
        gold = it["phones"].split() if tts else steer.refs(it)
        m_ab, m_ba = marked[steer.pair(a, b)], marked[steer.pair(b, a)]
        seeds = TTS_SEEDS if tts else (None,)
        ref, hit, n = None, {}, {"base": 0, "edit": 0}
        for sd in seeds:
            if tts and (it["utt"], sd, "base") not in rows:
                continue
            for name, arm in (("base", "base"), ("edit", edit_arm)):
                ph = rows.get((it["utt"], sd, arm) if tts else (it["utt"], arm))
                if ph is None:
                    if tts:
                        continue
                    raise SystemExit(f"{it['utt']}: no {arm} decode.")
                pos = steer.positions(gold, ph, m_ab, inv[b])
                check(
                    pos,
                    steer.tiers(tuple(gold), tuple(ph), m_ab, inv[b], m_ba),
                    ("marked",) + steer.UNMARKED,
                )
                if ref is None:
                    ref = [x[:2] for x in pos]
                    hit = {"base": [0] * len(pos), "edit": [0] * len(pos)}
                for i, x in enumerate(pos):
                    hit[name][i] += x[2]
                n[name] += 1
        if ref is None:
            continue
        for i, (p, t) in enumerate(ref):
            row = {
                "unit": it["utt"],
                "group": it["utt"] if tts else it["group"],
                "A": a,
                "B": b,
                "i": i,
                "p": p,
                "tier": TIER.get(t, "shared" if t == "shared" else "rare"),
                "notation": t == "marked" and is_notation(p, inv[b]),
                "hit": {k: v[i] for k, v in hit.items()},
            }
            if tts:
                row["n"] = dict(n)
            out.append(row)
    return out


def steer_inputs(model):
    if model != "tts":
        m = steer.load_marked()
        items = steer.load_items("report")
        rows = steer_decodes(model)
        arm = f"set:whitened:L{subspace.START[model]}:k{steer.K_MAX}:cum:B"
        return items, m["marked"], m["inv"], rows, arm
    d = paths.work("tts", "3_subspace", make=False)
    sets = paths.read_json(d / "unshared_sets.json")
    marked = {k: frozenset(v) for k, v in sets["unshared"].items()}
    inv = {k: frozenset(v) for k, v in sets["inv"].items()}
    items = [
        it
        for it in paths.read_jsonl(d / "items.jsonl")
        if it["target_B"] and it["target_B"] not in TTS_EXCLUDED
    ]
    names = {}
    for f in sorted((d / "generations").glob("*.jsonl")):
        for r in paths.read_jsonl(f):
            names[r["name"]] = (r["utt"], r["seed"], r["arm"])
    rows = {}
    for f in sorted((d / "transcripts").glob("*.jsonl")):
        for r in paths.read_jsonl(f):
            k = names.get(r["name"])
            if k and r["phones"] is not None and k[1] in TTS_SEEDS:
                rows.setdefault(k, r["phones"])
    return items, marked, inv, rows, TTS_EDIT


def steer_rows(model, workers):
    items, marked, inv, rows, arm = steer_inputs(model)
    items = [it for it in items if it["target_B"]]
    _G.update(marked=marked, inv=inv, rows=rows, arm=arm, tts=model == "tts")
    n = workers * 4
    out = []
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        for part in ex.map(_steer_chunk, [items[i::n] for i in range(n)]):
            out += part
    out.sort(key=lambda r: (r["unit"], r["i"]))
    return out


def tts_available(kind):
    """Whether the TTS transcripts this set reads are on disk."""
    if kind == "spliced":
        return paths.work(
            "tts", "spliced", "transcripts.jsonl", make=False
        ).exists()
    return paths.work("tts", "3_subspace", make=False).is_dir()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=("spliced", "steer"))
    ap.add_argument("--models", default=None, help="comma-separated")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    models = SPLICED_MODELS if a.set == "spliced" else STEER_MODELS
    if a.models:
        models = tuple(a.models.split(","))
    elif not tts_available(a.set):
        print(f"No TTS transcripts under work/tts; skipping the TTS ({a.set}).")
        models = tuple(m for m in models if m != "tts")
    for m in models:
        if a.set == "spliced":
            rows = spliced_rows(m)
        else:
            rows = steer_rows(m, a.workers)
        p = out_path(a.set, m)
        paths.write_jsonl(p, rows)
        tiers = collections.Counter(r["tier"] for r in rows)
        print(f"{a.set} {m}: {len(rows)} positions {dict(tiers)} -> {p}")


if __name__ == "__main__":
    main()
