"""Reads the probe on Spliced FLEURS, each half beside both languages.

Usage:
  python experiments/2_probe/06_read_spliced.py --model powsm [--limit N]

Per clip three encodes: ``a | b`` (TOG for both halves), ``a | pa`` and
``pb | b`` (SEP: each half beside another voice of its own language). A half
is read on the frames lying wholly inside it after a 0.12 s margin at both
ends; ``word`` marks frames whose centre lies inside one of the half's words.

Stores, at the probe's layer, the probability on [language a, language b]
per frame (fp16) in ``$PI_DATA/work/2_probe/spliced_<model>.jsonl``.
"""

import argparse
import importlib
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import models
from phonint import paths
from phonint import probe
from phonint.data import spliced_fleurs

SECTION = "2_probe"
SL = importlib.import_module("04_read_switchlingua")
TIMES = paths.METADATA / "spliced_fleurs_word_times.json"
CLASS = {
    "en": "English",
    "de": "german",
    "es": "es",
    "hi": "hi_in",
    "it": "italian",
    "ko": "ko_kr",
}


def reads_path(model):
    return paths.work(SECTION, f"spliced_{model}.jsonl")


def encodes(clip):
    """Returns ``{(cell, side): (input halves, index of the scored half)}``."""
    h = clip["halves"]
    return {
        ("tog", "a"): ((h["a"], h["b"]), 0),
        ("tog", "b"): ((h["a"], h["b"]), 1),
        ("same", "a"): ((h["a"], h["pa"]), 0),
        ("same", "b"): ((h["pb"], h["b"]), 1),
    }


def word_mask(j, off, fs, words):
    """Frames whose centre lies in a word, in doubled integer samples."""
    hop = int(round(fs * spliced_fleurs.SR))
    s = np.asarray(j, dtype=np.int64) * hop - int(off)
    c2 = 2 * s + hop
    m = np.zeros(len(c2), dtype=bool)
    for ws, we in words:
        m |= (c2 >= 2 * ws) & (c2 < 2 * we)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=models.NAMES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    mod = models.get(a.model)
    fs = mod.FRAME_SEC
    sr = spliced_fleurs.SR
    layer = probe.PRIMARY[a.model]
    pr = probe.load(a.model, layer)
    ci = {c: i for i, c in enumerate(pr.classes)}
    times = paths.read_json(TIMES)["halves"]
    clips = list(spliced_fleurs.clips().items())
    if a.limit:
        clips = clips[: a.limit]
    out = pathlib.Path(a.out) if a.out else reads_path(a.model)
    done = {r["uid"] for r in paths.read_jsonl(out)} if out.exists() else set()
    todo = [(k, c) for k, c in clips if k not in done]
    print(f"{len(todo)} clips to read")
    if not todo:
        return
    m = mod.load(device=a.device)
    with open(out, "a", encoding="utf-8") as fh:
        for n, (k, c) in enumerate(todo, 1):
            pair = [ci[CLASS[c["lang_a"]]], ci[CLASS[c["lang_b"]]]]
            cache, cells = {}, {}
            for (cell, side), (hs, pos) in encodes(c).items():
                key = tuple(h["key"] for h in hs)
                if key not in cache:
                    wav, starts = spliced_fleurs.input_audio(list(hs))
                    o = mod.encode(m, wav, sr, layers=[layer], want_ctc=False)
                    cache[key] = (pr.proba(o["H"][0])[:, pair], starts)
                p, starts = cache[key]
                h = hs[pos]
                off, n_s = starts[pos], h["hi"] - h["lo"]
                lo, hi = SL.inset(off / sr, (off + n_s) / sr, fs)
                j = np.arange(lo, min(hi, len(p)))
                if len(j) < 10:
                    raise SystemExit(f"{k} {cell}_{side}: {len(j)} frames")
                cells[f"{cell}_{side}"] = {
                    "j0": int(j[0]),
                    "p": p[j].astype(np.float16).astype(float).tolist(),
                    "word": word_mask(j, off, fs, times[h["key"]]).tolist(),
                }
            row = {
                "uid": k,
                "model": a.model,
                "layer": layer,
                "pair_classes": [pr.classes[i] for i in pair],
                "cells": cells,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
