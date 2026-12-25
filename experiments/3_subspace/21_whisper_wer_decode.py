"""Transcribes every clip of a Whisper WER item set with Whisper large-v3.

Usage:
  python experiments/3_subspace/21_whisper_wer_decode.py --set switchlingua
  python experiments/3_subspace/21_whisper_wer_decode.py --set splice

SwitchLingua: each span alone (SEP, clip ``<key>__<i>``) and each whole
recording (TOG, clip ``<key>``). Spliced FLEURS: ``<uid>__tog``,
``<uid>__same_a`` and ``<uid>__same_b``. Whisper picks the language itself;
the decode is deterministic (`phonint.wer.DECODE_OPTS`), and every clip is read
with ``whisper.load_audio``. Appends ``{clip, text, language}`` rows to
``work/subspace/whisper_wer/<set>/decodes.jsonl`` and skips clips already
there.
"""

import argparse
import inspect
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import wer
from phonint.data import switchlingua
from phonint.models import whisper as whisper_model


def clips(set_, items, limit):
    """Yields ``(clip id, audio path)`` for the first ``limit`` items."""
    meta = switchlingua.items() if set_ == "switchlingua" else None
    d = paths.work("subspace", "whisper_wer", "splice", "audio", make=False)
    for r in items[: limit or None]:
        if set_ == "switchlingua":
            k = r["key"]
            for i in range(len(r["spans"])):
                yield f"{k}__{i}", switchlingua.span_audio_path(k, i)
            yield k, switchlingua.source_path(meta[k])
        else:
            for name in r["clips"]:
                yield f"{r['uid']}__{name}", d / f"{r['uid']}__{name}.wav"


def check_defaults(whisper):
    sig = inspect.signature(whisper.transcribe).parameters
    got = {k: sig[k].default for k in wer.IMPLICIT_OPTS}
    if got != wer.IMPLICIT_OPTS:
        raise SystemExit(f"Whisper's transcribe defaults changed: {got}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=("switchlingua", "splice"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="first N items")
    a = ap.parse_args()

    d = paths.work("subspace", "whisper_wer", a.set)
    items = paths.read_jsonl(d / "items.jsonl")
    out = d / "decodes.jsonl"
    done = {r["clip"] for r in paths.read_jsonl(out)} if out.exists() else set()
    todo = [c for c in clips(a.set, items, a.limit) if c[0] not in done]
    print(f"{a.set}: {len(todo)} clips to decode", flush=True)
    if not todo:
        return
    import whisper

    check_defaults(whisper)
    m = whisper_model.load(a.device)
    t = time.time()
    with open(out, "a", encoding="utf-8") as f:
        for n, (cid, path) in enumerate(todo, 1):
            res = whisper.transcribe(
                m,
                whisper.load_audio(str(path)),
                verbose=None,
                **wer.DECODE_OPTS,
            )
            row = {
                "clip": cid,
                "text": res["text"],
                "language": res["language"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
