"""Generates every Spliced FLEURS input from its words' IPA (GPU).

Usage:
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/05_render_spliced.py \
      [--shard 0 --n-shards 1] [--limit N]

The inputs are `spliced_fleurs.decode_jobs`: each scored half alone
(``sep__<half>``) and two halves in one input (``two__<h1>+<h2>``: ``a | b``
for TOG, ``a | pa`` and ``pb | b`` for SAME), seeds 0 to 3. Features are built
word by word and stacked, and each word must come back as exactly its
reference phonemes. The vocoder's output depends on the CPU thread count, so
it is pinned to 2 threads, the setting of the stored generations. Resumable:
``work/tts/spliced/tokens/shard<i>of<n>.jsonl`` gets ``{job, seed, tokens,
n_phones, hit_max}`` and ``renders/<job>_s<seed>.wav`` the audio (24 kHz).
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
from phonint_tts import paths as tpaths  # noqa: E402

from phonint import paths  # noqa: E402
from phonint.data import spliced_fleurs  # noqa: E402

SEEDS = (0, 1, 2, 3)


def jobs():
    """Returns ``[{job, halves}]``, sorted by job name."""
    out = []
    for section, key, hs in spliced_fleurs.decode_jobs():
        name = f"sep__{key}" if section == "alone" else f"two__{key}"
        out.append({"job": name, "halves": hs})
    return sorted(out, key=lambda j: j["job"])


def job_feats(job):
    from phonint_tts import features

    rows = []
    for h in job["halves"]:
        for w in h["words"]:
            ph, f = features.ipa_to_features("".join(w["phones"]))
            if list(ph) != list(w["phones"]):
                raise SystemExit(f"{job['job']}: {w['phones']} -> {list(ph)}")
            rows.append(np.asarray(f, dtype=np.float32))
    return np.concatenate(rows, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--jobs", default=None, help="restrict to these jobs")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--adapter", default=None)
    a = ap.parse_args()

    seeds = [int(s) for s in a.seeds.split(",")]
    js = jobs()
    if a.jobs:
        want = set(a.jobs.split(","))
        js = [j for j in js if j["job"] in want]
    cells = [(j, s) for j in js for s in seeds][a.shard :: a.n_shards]
    if a.limit:
        cells = cells[: a.limit]
    tdir = tpaths.work("spliced", "tokens")
    rdir = tpaths.work("spliced", "renders")
    have = {}
    for f in sorted(tdir.glob("shard*.jsonl")):
        for r in paths.read_jsonl(f):
            have[(r["job"], r["seed"])] = r
    todo = [
        (j, s)
        for j, s in cells
        if (j["job"], s) not in have
        or not (rdir / f"{j['job']}_s{s}.wav").exists()
    ]
    print(f"{len(cells)} cells, {len(todo)} to do", flush=True)
    if not todo:
        return

    from phonint_tts import generate
    from phonint_tts import model

    tts = model.load(a.adapter)
    out = tdir / f"shard{a.shard}of{a.n_shards}.jsonl"
    with open(out, "a", encoding="utf-8") as fh:
        for n, (j, s) in enumerate(todo, 1):
            rec = have.get((j["job"], s))
            if rec is None:
                feats = job_feats(j)
                toks = generate.generate(tts, feats, s)
                rec = {
                    "job": j["job"],
                    "seed": s,
                    "tokens": toks,
                    "n_phones": int(len(feats)),
                    "hit_max": len(toks)
                    >= generate.MAX_TOK_PER_PHONE * len(feats),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                have[(j["job"], s)] = rec
            w = rdir / f"{j['job']}_s{s}.wav"
            if not w.exists():
                wav = generate.vocode(tts, rec["tokens"])
                generate.save_wav(w, wav, tts.sample_rate)
            if n % 20 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
