"""Cuts each generation at its language boundary; transcribes each span alone.

Usage:
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/03_transcribe_switchlingua.py \
      [--arms base,lmspan,wle_span,...] [--keys ...]

A whole-sentence generation is cut on its alignment (``02_align``) at the
file's own sample rate, ``y[round(t0 * sr):round(t1 * sr)]``, and each span is
written as 16-bit audio to ``<arm>/split/`` and transcribed by PhoneticXeus
(`phonint.models.xeus.transcribe`, which resamples to 16 kHz). A sentence
whose alignment failed, or with an empty span, is not transcribed.
``lmspan`` spans are generated alone, so each file is transcribed whole.
Resumable: ``work/tts/switchlingua/<arm>/spans.jsonl`` gets ``{key, seed,
spans}`` with ``spans = [{lang, phones}]``; ``phones`` is None when the call
failed.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import switch

from phonint import audio
from phonint import paths

ARMS = ("base", "lmspan") + tuple(switch.ARMS)


def jobs(arm, its, keys, seeds):
    """Returns ``[(key, seed, [(lang, wav, sr) or path])]`` to transcribe."""
    d = switch.arm_dir(arm, make=False)
    out = []
    if arm == "lmspan":
        for k in keys:
            for s in seeds:
                fs = [
                    (lg, d / "audio" / f"{k}__{i}_{lg}_s{s}.wav")
                    for i, (_, _, lg) in enumerate(its[k]["spans"])
                ]
                if all(p.exists() for _, p in fs):
                    out.append((k, s, fs))
        return out
    al = {(r["key"], r["seed"]): r for r in paths.read_jsonl(d / "align.jsonl")}
    for k in keys:
        for s in seeds:
            r = al.get((k, s))
            if r is None or not r["ok"]:
                continue
            fs = [
                (lg, d / "split" / f"{k}_s{s}__{i}_{lg}.wav", t0, t1)
                for i, (t0, t1, lg) in enumerate(r["runs"])
            ]
            out.append((k, s, (d / "audio" / f"{k}_s{s}.wav", fs)))
    return out


def cut(src, fs):
    """Writes each run of ``src``; returns ``[(lang, path)]`` or None."""
    y, sr = audio.load(src)
    segs = [y[int(round(t0 * sr)) : int(round(t1 * sr))] for *_, t0, t1 in fs]
    if not all(len(x) for x in segs):
        return None
    out = []
    for (lg, p, _, _), seg in zip(fs, segs, strict=True):
        p.parent.mkdir(parents=True, exist_ok=True)
        audio.write_wav(p, seg, sr)
        out.append((lg, p))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--keys", default=None)
    ap.add_argument("--seeds", default=",".join(map(str, switch.SEEDS)))
    a = ap.parse_args()

    from phonint.models import xeus

    its = switch.items()
    keys = sorted(its) if a.keys is None else a.keys.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    m = None
    for arm in a.arms.split(","):
        d = switch.arm_dir(arm, make=False)
        out_p = d / "spans.jsonl"
        done = set()
        if out_p.exists():
            done = {(r["key"], r["seed"]) for r in paths.read_jsonl(out_p)}
        todo = [j for j in jobs(arm, its, keys, seeds) if j[:2] not in done]
        print(f"{arm}: {len(todo)} sentences to transcribe", flush=True)
        if not todo:
            continue
        if m is None:
            m = xeus.load()
        with open(out_p, "a", encoding="utf-8") as fh:
            for k, s, spec in todo:
                fs = spec if arm == "lmspan" else cut(*spec)
                if fs is None:
                    print(f"  {k} s{s}: an empty span, not scored", flush=True)
                    continue
                spans = []
                for lg, p in fs:
                    try:
                        ph = xeus.transcribe(m, *audio.load(p))
                    except RuntimeError as e:
                        print(f"  {p.name}: {e}", flush=True)
                        ph = None
                    spans.append({"lang": lg, "phones": ph})
                row = {"key": k, "seed": s, "spans": spans}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
