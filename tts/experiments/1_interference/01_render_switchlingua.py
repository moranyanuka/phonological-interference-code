"""Generates the SwitchLingua sentences whole (TOG) and span by span (SEP).

Usage:
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/01_render_switchlingua.py \
      [--arms base,lmspan] [--keys de_101_0,...] [--seeds 0,1,2,3] \
      [--shard 0 --n-shards 1]

``base`` generates each sentence from the features of its whole IPA, seeds 0
to 3. ``lmspan`` generates each language span alone from its slice of the
same features (each span seeded with the sentence's seed). Resumable: rows go
to ``work/tts/switchlingua/<arm>/tokens/shard<i>of<n>.jsonl`` and audio (24 kHz,
16-bit) to ``<arm>/audio/<key>_s<seed>.wav`` or, for a span,
``<key>__<i>_<lang>_s<seed>.wav``.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import switch

from phonint import paths

ARMS = ("base", "lmspan")


def done_rows(arm):
    out = {}
    for f in sorted(switch.arm_dir(arm).glob("tokens/shard*.jsonl")):
        for r in paths.read_jsonl(f):
            out[(r["key"], r["seed"])] = r
    return out


def render_one(tts, arm, e, seed, adir, audio):
    from phonint_tts import generate

    _, feats = switch.item_feats(e)
    if arm == "base":
        parts = [(f"{e['key']}_s{seed}", feats)]
    else:
        parts = [
            (f"{e['key']}__{i}_{lg}_s{seed}", feats[lo:hi])
            for i, (lo, hi, lg) in enumerate(e["spans"])
        ]
    out = []
    for name, f in parts:
        toks = generate.generate(tts, f, seed)
        mx = generate.MAX_TOK_PER_PHONE * len(f)
        out.append(
            {
                "name": name,
                "n_tokens": len(toks),
                "hit_max": len(toks) >= mx,
                "tokens": toks,
            }
        )
        if audio:
            wav = generate.vocode(tts, toks)
            generate.save_wav(adir / f"{name}.wav", wav, tts.sample_rate)
    row = {"key": e["key"], "seed": seed}
    if arm == "base":
        row.update({k: out[0][k] for k in ("n_tokens", "hit_max", "tokens")})
    else:
        row["spans"] = [
            {"lang": lg, **o}
            for (_, _, lg), o in zip(e["spans"], out, strict=True)
        ]
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--keys", default=None)
    ap.add_argument("--seeds", default=",".join(map(str, switch.SEEDS)))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--no-audio", action="store_true")
    a = ap.parse_args()

    its = switch.items()
    keys = sorted(its) if a.keys is None else a.keys.split(",")
    keys = keys[a.shard :: a.n_shards]
    seeds = [int(s) for s in a.seeds.split(",")]
    arms = a.arms.split(",")
    if set(arms) - set(ARMS):
        raise SystemExit(f"unknown arms {sorted(set(arms) - set(ARMS))}")
    todo = []
    for arm in arms:
        done = done_rows(arm)
        todo += [(arm, k, s) for k in keys for s in seeds if (k, s) not in done]
    print(f"{len(todo)} generations to do", flush=True)
    if not todo:
        return

    from phonint_tts import model

    tts = model.load(a.adapter)
    fhs = {}
    try:
        for n, (arm, k, s) in enumerate(todo, 1):
            if arm not in fhs:
                p = switch.arm_dir(arm) / "tokens"
                p.mkdir(parents=True, exist_ok=True)
                fhs[arm] = open(
                    p / f"shard{a.shard}of{a.n_shards}.jsonl",
                    "a",
                    encoding="utf-8",
                )
            adir = switch.arm_dir(arm) / "audio"
            row = render_one(tts, arm, its[k], s, adir, not a.no_audio)
            fhs[arm].write(json.dumps(row, ensure_ascii=False) + "\n")
            fhs[arm].flush()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    finally:
        for fh in fhs.values():
            fh.close()


if __name__ == "__main__":
    main()
