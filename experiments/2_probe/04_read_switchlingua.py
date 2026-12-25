"""Reads the probe on SwitchLingua: each span alone and inside its recording.

Usage:
  python experiments/2_probe/04_read_switchlingua.py --model powsm [--limit N]

Per recording, one encode of the whole recording (TOG) and, per language
span, one encode of the span with 1 s of its own audio wrapped onto each end
(SEP; the pad keeps the span's edge frames from reading an empty context
while adding none of the other language). Spans are inset by 0.12 s at both
ends and snapped to the frame grid, so frame ``i`` of the span is frame
``a + i`` of the recording; spans under 0.4 s after the inset are skipped.
Audio is decoded with ffmpeg to 16 kHz 16-bit.

Stores, at the probe's layer, the probability on [English, partner] per frame
(rounded to 4 decimals) in ``$PI_DATA/work/2_probe/sl_<model>.jsonl``.
"""

import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import audio
from phonint import models
from phonint import paths
from phonint import probe
from phonint.data import switchlingua

SECTION = "2_probe"
MARGIN = 0.12
FLOOR = 0.4
PAD_SEC = 1.0
MIN_INPUT_SEC = {"powsm": 1.0}
CLASS = {
    "en": "English",
    "de": "german",
    "es": "es",
    "fr": "fr",
    "hi": "hi_in",
    "it": "italian",
    "ko": "ko_kr",
}


def reads_path(model):
    return paths.work(SECTION, f"sl_{model}.jsonl")


def inset(t0, t1, fs):
    """Returns the frame range ``[a, b)`` of a span inset by MARGIN."""
    a = int(math.ceil((t0 + MARGIN) / fs - 1e-9))
    b = int(math.floor((t1 - MARGIN) / fs + 1e-9))
    return a, b


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=models.NAMES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    mod = models.get(a.model)
    fs = mod.FRAME_SEC
    layer = probe.PRIMARY[a.model]
    pr = probe.load(a.model, layer)
    ci = {c: i for i, c in enumerate(pr.classes)}
    items = sorted(switchlingua.items().items())
    if a.limit:
        items = items[: a.limit]
    out = pathlib.Path(a.out) if a.out else reads_path(a.model)
    done = set()
    if out.exists():
        done = {r["uid"] for r in paths.read_jsonl(out)}
    todo = [(k, e) for k, e in items if k not in done]
    print(f"{len(todo)} recordings to read")
    if not todo:
        return
    m = mod.load(device=a.device)
    pad_f = int(round(PAD_SEC / fs))
    floor = int(round(MIN_INPUT_SEC.get(a.model, 0.0) * mod.SR))

    def pair_p(wav, pair):
        o = mod.encode(m, wav, mod.SR, layers=[layer], want_ctc=False)
        return pr.proba(o["H"][0])[:, pair].astype(np.float32)

    with open(out, "a", encoding="utf-8") as fh:
        for n, (k, e) in enumerate(todo, 1):
            wav, sr = audio.load_ffmpeg(switchlingua.source_path(e), mod.SR)
            l2 = e["pair"].split("-")[0]
            pair = [ci[CLASS["en"]], ci[CLASS[l2]]]
            whole = pair_p(wav, pair)
            spans = []
            for i, (t0, t1, _) in enumerate(e["runs"]):
                lo, hi = inset(t0, t1, fs)
                if hi <= lo or (hi - lo) * fs < FLOOR:
                    spans.append({"i": i, "a": lo, "b": hi, "scored": False})
                    continue
                s0, s1 = int(round(lo * fs * sr)), int(round(hi * fs * sr))
                seg = wav[s0:s1]
                pad_n = int(round(pad_f * fs * sr))
                p = pair_p(np.pad(seg, (pad_n, pad_n), mode="wrap"), pair)
                n_take = min(hi - lo, len(p) - pad_f)
                spans.append(
                    {
                        "i": i,
                        "a": lo,
                        "b": hi,
                        "scored": True,
                        "n_alone": mod.n_frames(max(len(seg), floor)),
                        "sep_p": np.round(
                            p[pad_f : pad_f + n_take], 4
                        ).tolist(),
                    }
                )
            row = {
                "uid": k,
                "model": a.model,
                "layer": layer,
                "frame_sec": fs,
                "pair_classes": [pr.classes[j] for j in pair],
                "n_whole": int(len(whole)),
                "tog_p": np.round(whole, 4).tolist(),
                "spans": spans,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
