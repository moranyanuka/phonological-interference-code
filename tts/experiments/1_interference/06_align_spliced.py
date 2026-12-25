"""Finds the half boundary in each two-half Spliced FLEURS generation (GPU).

Usage (in the aligner environment, ``tts/requirements-align.txt``):
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/06_align_spliced.py --aligner mms
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/06_align_spliced.py --aligner qwen3

Word times come from the MMS forced aligner (``ctc-forced-aligner``,
``edges`` star placement, each half's words romanized by uroman in its own
language, audio resampled to 16 kHz by ffmpeg) for every two-half input that
has a language other than Korean, and from Qwen3-ForcedAligner-0.6B for the
Korean-only ones. An alignment is used only when it returns exactly the
input's words, in order and inside the clip (MMS also: every word's token is
in the model's vocabulary and comes back whole). The cut is the midpoint of
the gap between the first half's last word and the second half's first word,
and must lie more than 20 ms inside the clip. Resumable:
``work/tts/spliced/align_<aligner>.jsonl`` gets ``{render, align, dur, ok,
notes, cut}``.
"""

import argparse
import importlib.util
import json
import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np
from phonint_tts import paths as tpaths

from phonint import paths

HERE = pathlib.Path(__file__).resolve().parent
SR = 16000
ISO = {
    "en": "eng",
    "de": "deu",
    "es": "spa",
    "hi": "hin",
    "it": "ita",
    "ko": "kor",
}
QWEN_LANG = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "hi": "English",
    "it": "Italian",
    "ko": "English",
}
SEEDS = (0, 1, 2, 3)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def aligner_of(job):
    return "qwen3" if all(h["lang"] == "ko" for h in job["halves"]) else "mms"


def place_cut(rec, n1):
    """Adds the cut (seconds) between word ``n1 - 1`` and word ``n1``."""
    if rec["ok"]:
        al = rec["align"]
        cut = round((al[n1 - 1][2] + al[n1][1]) / 2.0, 3)
        if not 0.02 < cut < rec["dur"] - 0.02:
            rec["notes"].append(
                f"cut {cut} is not inside the {rec['dur']} s clip"
            )
            rec["ok"] = False
        else:
            rec["cut"] = cut
    return rec


def load_16k(path):
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


class Mms:
    """The MMS aligner and its checks, one clip at a time."""

    def __init__(self):
        from ctc_forced_aligner import load_alignment_model
        import torch

        self.model, self.tok = load_alignment_model("cuda", dtype=torch.float32)
        self.vocab = {k.lower() for k in self.tok.get_vocab()}

    @staticmethod
    def tokens_for(groups):
        from ctc_forced_aligner import preprocess_text

        ts, xs = ["<star>"], ["<star>"]
        for words, iso in groups:
            t, x = preprocess_text(
                " ".join(words),
                romanize=True,
                language=iso,
                split_size="word",
                star_frequency="edges",
            )
            if not (x[0] == x[-1] == "<star>" and t[0] == t[-1] == "<star>"):
                raise SystemExit(
                    f"unexpected star layout: {x[:2]} ... {x[-2:]}"
                )
            ts += t[1:-1]
            xs += x[1:-1]
        return ts + ["<star>"], xs + ["<star>"]

    def align(self, y, groups):
        from ctc_forced_aligner import generate_emissions
        from ctc_forced_aligner import get_alignments
        from ctc_forced_aligner import get_spans
        from ctc_forced_aligner import postprocess_results
        import torch

        words = [w for ws, _ in groups for w in ws]
        if any(not w or any(c.isspace() for c in w) for w in words):
            raise SystemExit(f"a word is empty or holds whitespace: {words}")
        dur = round(len(y) / SR, 3)
        ts, xs = self.tokens_for(groups)
        wtok = [a for a, b in zip(ts, xs, strict=True) if b != "<star>"]
        if [b for b in xs if b != "<star>"] != words:
            raise SystemExit("the package split the text differently")
        notes = []
        for i, t in enumerate(wtok):
            if not t.strip():
                notes.append(f"word {i} {words[i]!r} romanizes to nothing")
            bad = [c for c in t.split(" ") if c and c not in self.vocab]
            if bad:
                notes.append(
                    f"word {i} {words[i]!r}: {bad} not in the vocabulary"
                )
        res = []
        if not notes:
            wav = torch.from_numpy(np.ascontiguousarray(y))
            wav = wav.to(self.model.dtype).to(self.model.device)
            emissions, stride = generate_emissions(
                self.model, wav, batch_size=4
            )
            try:
                segs, scores, blank = get_alignments(emissions, ts, self.tok)
                spans = get_spans(ts, segs, blank)
                raw = postprocess_results(
                    xs, spans, stride, scores, float("-inf")
                )
                for i in range(1, len(raw)):
                    ov = raw[i - 1]["end"] - raw[i]["start"]
                    if ov > stride / 1000 + 1e-9:
                        notes.append(f"unit {i}: overlap {ov:.3f}s > one frame")
                res = postprocess_results(xs, spans, stride, scores)
                for i, (a, b) in enumerate(zip(ts, xs, strict=True)):
                    if b == "<star>":
                        continue
                    got = [
                        s.label
                        for s in spans[i]
                        if s.label not in (blank, "<star>")
                    ]
                    if got != a.split(" "):
                        notes.append(f"unit {i} {b!r}: labels {got}")
            except (AssertionError, ValueError, IndexError) as e:
                notes.append(f"aligner raised {type(e).__name__}: {e}")
        if not notes:
            if len(res) != len(words):
                notes.append(
                    f"unit count {len(res)} != word count {len(words)}"
                )
            else:
                prev = 0.0
                for i, (w, r) in enumerate(zip(words, res, strict=True)):
                    if r["text"] != w:
                        notes.append(
                            f"word {i}: asked {w!r}, got {r['text']!r}"
                        )
                    if r["end"] < r["start"]:
                        notes.append(f"word {i}: end before start")
                    if r["start"] < prev - 1e-6:
                        notes.append(f"word {i}: start goes back from {prev}")
                    prev = max(prev, r["end"])
                if prev > dur + 0.05:
                    notes.append(
                        f"alignment ends at {prev:.2f}s, past {dur:.2f}s"
                    )
        return {
            "align": [
                [r["text"], round(r["start"], 3), round(r["end"], 3)]
                for r in res
            ],
            "ok": not notes,
            "notes": notes,
        }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--aligner", choices=("mms", "qwen3"), required=True)
    ap.add_argument("--jobs", default=None, help="restrict to these jobs")
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()

    import soundfile as sf

    render = _load("05_render_spliced")
    js = [
        j
        for j in render.jobs()
        if j["job"].startswith("two__") and aligner_of(j) == a.aligner
    ]
    if a.jobs:
        want = set(a.jobs.split(","))
        js = [j for j in js if j["job"] in want]
    rdir = tpaths.work("spliced", "renders")
    out_p = tpaths.work("spliced") / f"align_{a.aligner}.jsonl"
    done = set()
    if out_p.exists():
        done = {r["render"] for r in paths.read_jsonl(out_p)}
    todo = [
        (f"{j['job']}_s{s}", j)
        for j in js
        for s in SEEDS
        if f"{j['job']}_s{s}" not in done
        and (rdir / f"{j['job']}_s{s}.wav").exists()
    ]
    print(f"{len(todo)} generations to align", flush=True)
    if not todo:
        return

    def write(fh, key, j, rec, dur):
        rec = place_cut(
            {"render": key, **rec, "dur": dur}, len(j["halves"][0]["words"])
        )
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(out_p, "a", encoding="utf-8") as fh:
        if a.aligner == "mms":
            mms = Mms()
            for key, j in todo:
                wav = rdir / f"{key}.wav"
                y, sr = sf.read(str(wav), dtype="float32")
                groups = [
                    ([w["w"] for w in h["words"]], ISO[h["lang"]])
                    for h in j["halves"]
                ]
                write(
                    fh,
                    key,
                    j,
                    mms.align(load_16k(wav), groups),
                    round(len(y) / sr, 3),
                )
                fh.flush()
            return
        from qwen_asr import Qwen3ForcedAligner
        import torch

        sl = _load("02_align_switchlingua")
        model = Qwen3ForcedAligner.from_pretrained(
            sl.resolve_model(), dtype=torch.bfloat16, device_map="cuda:0"
        )
        for i in range(0, len(todo), a.batch):
            chunk = todo[i : i + a.batch]
            wavs = [
                sf.read(str(rdir / f"{k}.wav"), dtype="float32")
                for k, _ in chunk
            ]
            words = [
                [w["w"] for h in j["halves"] for w in h["words"]]
                for _, j in chunk
            ]
            res = model.align(
                audio=list(wavs),
                text=[" ".join(ws) for ws in words],
                language=[QWEN_LANG[j["halves"][0]["lang"]] for _, j in chunk],
            )
            for (key, j), (y, sr), ws, r in zip(
                chunk, wavs, words, res, strict=True
            ):
                al = [[it.text, it.start_time, it.end_time] for it in r]
                dur = round(len(y) / sr, 3)
                notes = sl.check(ws, al, dur)
                write(
                    fh,
                    key,
                    j,
                    {"align": al, "ok": not notes, "notes": notes},
                    dur,
                )
            fh.flush()


if __name__ == "__main__":
    main()
