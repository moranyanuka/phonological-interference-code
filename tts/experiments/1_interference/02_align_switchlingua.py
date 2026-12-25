"""Finds the language boundary in each whole-sentence generation (GPU).

Usage (in the aligner environment, ``tts/requirements-align.txt``):
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/02_align_switchlingua.py \
      [--arms base,wle_span,...] [--keys ...] [--batch 6]

Qwen3-ForcedAligner-0.6B gives word times for the sentence's own words (Hindi
words as their Latin transliteration, ``align_words.json``; the aligner's
language is the pair's other language, English for Hindi and Korean, which
only selects the whitespace tokenizer). An alignment is used only when it has
one unit per word, each unit is the word, times run forward and end inside
the clip, and every language run is at least 20 ms long. The cut between two
runs is the midpoint between the last word of one and the first word of the
next. Resumable: ``work/tts/switchlingua/<arm>/align.jsonl`` gets ``{key, seed,
align, sr, dur, ok, notes, runs}``; ``runs`` is ``[[t0, t1, lang]]``.
"""

import argparse
import json
import pathlib
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import switch

from phonint import paths

MODEL_ID = "Qwen/Qwen3-ForcedAligner-0.6B"
LANG_NAME = {
    "es": "Spanish",
    "en": "English",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "hi": "English",
    "ko": "English",
}
ALIGN_WORDS = pathlib.Path(__file__).resolve().parent / "align_words.json"
MIN_RUN_SEC = 0.02
TOG_ARMS = ("base",) + tuple(switch.ARMS)


def align_words(e, translit):
    return translit.get(e["key"]) or [w["w"] for w in e["words"]]


def clean_token(tok):
    """The aligner's own token cleaning: letters, numbers and ``'``."""
    return "".join(
        ch
        for ch in tok
        if ch == "'" or unicodedata.category(ch)[0] in ("L", "N")
    )


def runs_of(words):
    """Word runs of one language, ``[[lo, hi, lang]]``."""
    out = []
    for i, w in enumerate(words):
        if out and out[-1][2] == w["lang"]:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1, w["lang"]])
    return out


def check(forms, items, dur):
    """Returns the reasons an alignment may not be cut on (empty if none)."""
    if len(items) != len(forms):
        return [f"unit count {len(items)} != word count {len(forms)}"]
    notes = []
    for i, (f, it) in enumerate(zip(forms, items, strict=True)):
        if clean_token(f) != it[0]:
            notes.append(f"word {i}: asked {clean_token(f)!r}, got {it[0]!r}")
    prev = 0.0
    for i, (_, s, en) in enumerate(items):
        if en < s:
            notes.append(f"word {i}: end {en} < start {s}")
        if s < prev - 1e-6:
            notes.append(f"word {i}: start {s} goes back from {prev}")
        prev = max(prev, en)
    if dur and prev > dur + 0.05:
        notes.append(f"alignment ends at {prev:.2f}s, past the {dur:.2f}s clip")
    return notes


def time_runs(words, items, dur):
    """Returns ``[[t0, t1, lang]]`` cut at the midpoints, or None."""
    rs = runs_of(words)
    cut = [
        round((items[r[0] - 1][2] + items[r[0]][1]) / 2.0, 3) for r in rs[1:]
    ]
    out = [
        [0.0 if n == 0 else cut[n - 1], dur if n == len(cut) else cut[n], r[2]]
        for n, r in enumerate(rs)
    ]
    if any(r[1] - r[0] < MIN_RUN_SEC for r in out):
        return None
    return out


def resolve_model():
    import os

    local = os.environ.get("PI_QWEN_ALIGNER")
    if local:
        return local
    from huggingface_hub import snapshot_download

    return snapshot_download(MODEL_ID)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", default=",".join(TOG_ARMS))
    ap.add_argument("--keys", default=None)
    ap.add_argument("--seeds", default=",".join(map(str, switch.SEEDS)))
    ap.add_argument("--batch", type=int, default=6)
    a = ap.parse_args()

    from qwen_asr import Qwen3ForcedAligner
    import soundfile as sf
    import torch

    its = switch.items()
    translit = json.loads(ALIGN_WORDS.read_text(encoding="utf-8"))
    keys = sorted(its) if a.keys is None else a.keys.split(",")
    seeds = [int(s) for s in a.seeds.split(",")]
    model = None
    for arm in a.arms.split(","):
        d = switch.arm_dir(arm, make=False)
        out_p = d / "align.jsonl"
        done = set()
        if out_p.exists():
            done = {(r["key"], r["seed"]) for r in paths.read_jsonl(out_p)}
        jobs = [
            (k, s, d / "audio" / f"{k}_s{s}.wav")
            for k in keys
            for s in seeds
            if (k, s) not in done and (d / "audio" / f"{k}_s{s}.wav").exists()
        ]
        print(f"{arm}: {len(jobs)} clips to align", flush=True)
        if not jobs:
            continue
        if model is None:
            model = Qwen3ForcedAligner.from_pretrained(
                resolve_model(), dtype=torch.bfloat16, device_map="cuda:0"
            )
        by_pair = {}
        for j in jobs:
            by_pair.setdefault(its[j[0]]["pair"], []).append(j)
        with open(out_p, "a", encoding="utf-8") as fh:
            for pair, pj in sorted(by_pair.items()):
                lang = LANG_NAME[pair.split("-")[0]]
                for i in range(0, len(pj), a.batch):
                    chunk = pj[i : i + a.batch]
                    wavs = [
                        sf.read(str(p), dtype="float32") for _, _, p in chunk
                    ]
                    res = model.align(
                        audio=[(y, sr) for y, sr in wavs],
                        text=[
                            " ".join(align_words(its[k], translit))
                            for k, _, _ in chunk
                        ],
                        language=[lang] * len(chunk),
                    )
                    for (k, s, _), (y, sr), r in zip(
                        chunk, wavs, res, strict=True
                    ):
                        e = its[k]
                        al = [[it.text, it.start_time, it.end_time] for it in r]
                        dur = round(len(y) / sr, 3)
                        notes = check(align_words(e, translit), al, dur)
                        runs = None
                        if not notes:
                            runs = time_runs(e["words"], al, dur)
                            if runs is None:
                                notes = ["a language run is shorter than 20 ms"]
                        row = {
                            "key": k,
                            "seed": s,
                            "align": al,
                            "sr": int(sr),
                            "dur": dur,
                            "ok": not notes,
                            "notes": notes,
                            "runs": runs,
                        }
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()


if __name__ == "__main__":
    main()
