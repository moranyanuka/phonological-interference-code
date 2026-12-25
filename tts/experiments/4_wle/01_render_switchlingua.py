"""Generates the SwitchLingua sentences chunk by chunk, edited or not (GPU).

Usage:
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/4_wle/01_render_switchlingua.py \
      [--arms wle_span,wle_fixed,...] [--keys de_101_0,...] [--seeds 0,1,2,3] \
      [--shard 0 --n-shards 1]

Each chunk is generated from the phonemes up to its end and every token
before it (`generate.generate_chunked`); chunk 0 is never edited. The arms
(`switch.ARMS`):

  chunks_span        no edit; the chunks are the language spans.
  chunks_fixed       no edit; chunks of about 12 phonemes (the fixed-window
                     plan).
  wle_span           span window: the target is the mean state of the
                     chunk's own phonemes generated alone.
  wle_fixed          fixed window: the target is the mean state of a window
                     of about 24 phonemes around the chunk, generated alone.
  oracle             the target is the fitted centroid of the span's known
                     language.
  *_random           the same targets through a random rank-15 basis.

Every edit sets the subspace coordinates of each decode step at blocks 14 to
22 to the target's: ``h <- h - ((h - c) B) A^T``. Resumable: rows go to
``work/tts/switchlingua/<arm>/tokens/shard<i>of<n>.jsonl`` with the chunk
records (plan, token counts, what a window target reads as); audio to
``<arm>/audio/<key>_s<seed>.wav`` (24 kHz, 16-bit).
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import switch

from phonint import paths


def done_rows(arm):
    out = {}
    for f in sorted(switch.arm_dir(arm).glob("tokens/shard*.jsonl")):
        for r in paths.read_jsonl(f):
            out[(r["key"], r["seed"])] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default=",".join(switch.ARMS))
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
    if set(arms) - set(switch.ARMS):
        raise SystemExit(f"unknown arms {sorted(set(arms) - set(switch.ARMS))}")
    todo = []
    for arm in arms:
        done = done_rows(arm)
        todo += [(arm, k, s) for k in keys for s in seeds if (k, s) not in done]
    print(f"{len(todo)} generations to do", flush=True)
    if not todo:
        return

    from phonint_tts import generate
    from phonint_tts import model

    tts = model.load(a.adapter)
    editor = switch.Editor(tts)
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
            toks, chunks = switch.render_chunked(tts, editor, its[k], arm, s)
            if not a.no_audio:
                wav = generate.vocode(tts, toks)
                generate.save_wav(
                    switch.arm_dir(arm) / "audio" / f"{k}_s{s}.wav",
                    wav,
                    tts.sample_rate,
                )
            row = {
                "key": k,
                "seed": s,
                "n_tokens": len(toks),
                "tokens": toks,
                "chunks": chunks,
            }
            fhs[arm].write(json.dumps(row, ensure_ascii=False) + "\n")
            fhs[arm].flush()
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    finally:
        for fh in fhs.values():
            fh.close()
        editor.close()


if __name__ == "__main__":
    main()
