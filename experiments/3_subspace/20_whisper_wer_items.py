"""Builds the SwitchLingua word references for Whisper's word error rate.

Usage:
  python experiments/3_subspace/20_whisper_wer_items.py

Needs the span cuts of ``experiments/1_interference/01_cut_switchlingua.py``.
Writes ``work/subspace/whisper_wer/switchlingua/items.jsonl``: per recording
the pair and, per language span, its language and its reference words (the
tagged words of the recording, so the spans concatenate to the whole).
"""

import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import soundfile as sf

from phonint import paths
from phonint.data import switchlingua

TOL = 0.020


def word_runs(words):
    """Returns ``[lo, hi, lang]`` per same-language run of word indices."""
    out = []
    for i, w in enumerate(words):
        if out and out[-1][2] == w["lang"]:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, w["lang"]])
    return out


def main():
    rows = []
    for k, e in sorted(switchlingua.items().items()):
        words = e["words"]
        runs = word_runs(words)
        if [r[2] for r in runs] != [r[2] for r in e["runs"]]:
            raise SystemExit(f"{k}: word runs and cut runs disagree.")
        langs = sorted(r[2] for r in runs)
        if langs != sorted(["en", e["pair"].split("-")[0]]):
            raise SystemExit(f"{k}: expected one English and one partner span.")
        spans = []
        for i, ((lo, hi, lang), (t0, t1, _)) in enumerate(
            zip(runs, e["runs"], strict=True)
        ):
            info = sf.info(str(switchlingua.span_audio_path(k, i)))
            if abs(info.frames / info.samplerate - (t1 - t0)) > TOL:
                raise SystemExit(f"{k}: span {i} audio does not last t1 - t0.")
            spans.append({"lang": lang, "ref": [w["w"] for w in words[lo:hi]]})
        rows.append({"key": k, "pair": e["pair"], "spans": spans})
    per = collections.Counter(r["pair"] for r in rows)
    if len(rows) != 288 or set(per.values()) != {48}:
        raise SystemExit(f"Expected 288 recordings, 48 per pair: {dict(per)}")
    out = paths.work("subspace", "whisper_wer", "switchlingua", "items.jsonl")
    paths.write_jsonl(out, rows)
    print(f"{len(rows)} recordings -> {out}")


if __name__ == "__main__":
    main()
