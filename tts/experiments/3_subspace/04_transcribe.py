"""Transcribes every steering generation with PhoneticXeus (GPU).

Usage:
  CUDA_VISIBLE_DEVICES=0 python tts/experiments/3_subspace/04_transcribe.py \
      [--shard 0 --n-shards 1]

One file at a time at its own rate (`phonint.models.xeus.transcribe` resamples
to 16 kHz). Resumable: appends ``{name, utt, arm, seed, phones}`` to
``work/tts/3_subspace/transcripts/shard<i>of<n>.jsonl``; ``phones`` is None when
the call failed (the generation is then unscored) and ``[]`` when Xeus wrote
nothing.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tts_paths

from phonint import paths
from phonint.models import xeus

SECTION = "3_subspace"


def rows(sub):
    out = {}
    for f in sorted(tts_paths.work(SECTION, sub).glob("shard*.jsonl")):
        for r in paths.read_jsonl(f):
            out[r["name"]] = r
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--names", default=None, help="restrict to these records")
    a = ap.parse_args()

    import torchaudio

    gen = rows("generations")
    have = rows("transcripts")
    names = sorted(gen)[a.shard :: a.n_shards]
    if a.names:
        names = [n for n in names if n in set(a.names.split(","))]
    todo = [n for n in names if n not in have]
    print(f"{len(todo)} of {len(names)} to transcribe", flush=True)
    if not todo:
        return
    m = xeus.load()
    out = tts_paths.work(
        SECTION, "transcripts", f"shard{a.shard}of{a.n_shards}.jsonl"
    )
    with open(out, "a", encoding="utf-8") as fh:
        for i, n in enumerate(todo, 1):
            r = gen[n]
            wav = tts_paths.work(SECTION, "renders", f"{n}.wav")
            try:
                w, sr = torchaudio.load(str(wav))
                ph = xeus.transcribe(m, w, sr)
            except Exception as e:  # noqa: BLE001
                print(f"{n}: {type(e).__name__}: {e}", flush=True)
                ph = None
            rec = {k: r[k] for k in ("name", "utt", "arm", "seed")}
            rec["phones"] = ph
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"{i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
