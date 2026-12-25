"""Generates every item under each steering arm (GPU).

Usage:
  CUDA_VISIBLE_DEVICES=0 python tts/experiments/3_subspace/03_generate.py \
      [--scope headline] [--arms base,toward_B,...] [--shard 0 --n-shards 1]

Each generation is the whole utterance from its features, seeded once; an edit
acts at every decode step (each speech token after the first) of blocks 14 to
22 (`steering.edit`). ``rand1``/``rand2`` take their size from ``toward_B``'s
mean edit size at each block for the same utterance and seed, so ``toward_B``
is generated first. Every edited block must fire once per decode step.

Resumable: ``work/tts/3_subspace/generations/shard<i>of<n>.jsonl`` gets one row
per (utterance, arm, seed) with ``tokens``, ``n_tokens``, ``hit_max`` and per
block ``n_fired``, ``disp`` (mean edit size) and ``norm`` (mean row norm); the
audio goes to ``renders/<name>.wav`` (24 kHz, 16-bit).
"""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
from phonint_tts import edit as edit_lib  # noqa: E402
from phonint_tts import features  # noqa: E402
from phonint_tts import generate  # noqa: E402
from phonint_tts import paths as tts_paths  # noqa: E402
from phonint_tts import steering  # noqa: E402

from phonint import paths  # noqa: E402
from phonint import subspace  # noqa: E402

SECTION = "3_subspace"
ORDER = {"base": 0, "set": 1, "pair": 1, "erase": 1, "rand": 2}


def name(utt, arm, seed):
    return f"{utt}__{arm}__s{seed}"


def load_done(d):
    done = {}
    for f in sorted(d.glob("shard*.jsonl")):
        for r in paths.read_jsonl(f):
            done[r["name"]] = r
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scope", default="headline", choices=steering.SCOPES)
    ap.add_argument("--arms", default=None, help="default: the scope's arms")
    ap.add_argument("--seeds", default=None, help="restrict to these seeds")
    ap.add_argument("--utts", default=None, help="restrict to these utterances")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()

    arms = a.arms.split(",") if a.arms else list(steering.SCOPE_ARMS[a.scope])
    arms.sort(key=lambda x: ORDER[steering.ARMS[x]["kind"]])
    only_seeds = {int(s) for s in a.seeds.split(",")} if a.seeds else None
    items = steering.scoped(
        paths.read_jsonl(tts_paths.work(SECTION, "items.jsonl")), a.scope
    )
    if a.utts:
        want = set(a.utts.split(","))
        items = [it for it in items if it["utt"] in want]
    items = sorted(items, key=lambda it: (it["lang"], it["utt"]))
    items = items[a.shard :: a.n_shards]
    gdir = tts_paths.work(SECTION, "generations")
    done = load_done(gdir)
    plan = [
        (it, arm, s)
        for it in items
        for arm in arms
        if steering.due(arm, it)
        for s in steering.ARMS[arm]["seeds"]
        if (only_seeds is None or s in only_seeds)
        and name(it["utt"], arm, s) not in done
    ]
    print(f"{len(items)} items, {len(plan)} generations to do", flush=True)
    if not plan:
        return

    from phonint_tts import model

    bases = {b: subspace.load("cv3", b) for b in steering.BLOCKS}
    tts = model.load(a.adapter)
    hooks = edit_lib.install(tts, steering.BLOCKS)
    out = gdir / f"shard{a.shard}of{a.n_shards}.jsonl"
    feats_of = {}
    with open(out, "a", encoding="utf-8") as fh:
        for i, (it, arm, seed) in enumerate(plan):
            if it["utt"] not in feats_of:
                ph, f = features.ipa_to_features(
                    it["tts_text"], language=it["lang"]
                )
                if list(ph) != it["phones"].split():
                    raise SystemExit(f"{it['utt']}: phonemes changed")
                feats_of = {it["utt"]: f}
            feats = feats_of[it["utt"]]
            spec = steering.ARMS[arm]
            partner = None
            if spec["kind"] == "rand":
                partner = done.get(name(it["utt"], spec["partner"], seed))
                if partner is None:
                    raise SystemExit(f"{arm}: {spec['partner']} is missing")
            edit_lib.disarm_all(hooks)
            if spec["kind"] != "base":
                for b in steering.BLOCKS:
                    hooks[b].arm(
                        steering.edit(
                            arm,
                            bases[b],
                            b,
                            it,
                            partner and partner["disp"][str(b)],
                        )
                    )
            toks = generate.generate(tts, feats, seed)
            hit_max = len(toks) >= generate.MAX_TOK_PER_PHONE * len(feats)
            want = len(toks) - 1 if hit_max else len(toks)
            rec = {
                "name": name(it["utt"], arm, seed),
                "utt": it["utt"],
                "arm": arm,
                "seed": seed,
                "lang": it["lang"],
                "target": steering.arm_target(arm, it),
                "tokens": toks,
                "n_tokens": len(toks),
                "n_phones": len(feats),
                "hit_max": bool(hit_max),
            }
            if spec["kind"] != "base":
                for b in steering.BLOCKS:
                    if hooks[b].n_fired != want:
                        raise SystemExit(
                            f"{rec['name']}: block {b} fired "
                            f"{hooks[b].n_fired}x for {len(toks)} tokens"
                        )
                rec["n_fired"] = {str(b): hooks[b].n_fired for b in hooks}
                rec["disp"] = {
                    str(b): float(np.mean(h.disp)) for b, h in hooks.items()
                }
                rec["norm"] = {
                    str(b): float(np.mean(h.norm)) for b, h in hooks.items()
                }
            edit_lib.disarm_all(hooks)
            if not a.no_audio:
                wav = generate.vocode(tts, toks)
                generate.save_wav(
                    tts_paths.work(SECTION, "renders", f"{rec['name']}.wav"),
                    wav,
                    tts.sample_rate,
                )
                rec["dur"] = len(wav) / tts.sample_rate
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            done[rec["name"]] = rec
            if (i + 1) % 20 == 0 or i + 1 == len(plan):
                print(f"{i + 1}/{len(plan)}", flush=True)
    edit_lib.close_all(hooks)


if __name__ == "__main__":
    main()
