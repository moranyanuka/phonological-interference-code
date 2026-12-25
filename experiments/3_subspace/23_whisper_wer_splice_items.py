"""Builds the Spliced FLEURS clips and word references for Whisper.

Usage:
  python experiments/3_subspace/23_whisper_wer_splice_items.py

Needs the prepared FLEURS audio of ``scripts/build_spliced_fleurs.py``. Writes,
under ``work/subspace/whisper_wer/splice/``, one 16 kHz float wav per input,
``tog`` (a | b), ``same_a`` (a | pa) and ``same_b`` (pb | b), built by
`phonint.data.spliced_fleurs.input_audio`, and ``items.jsonl`` with each
half's language and words.
"""

import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import soundfile as sf

from phonint import paths
from phonint.data import spliced_fleurs

CLIPS = {
    "tog": (("a", "b"), ("a", "b")),
    "same_a": (("a", "pa"), ("a",)),
    "same_b": (("pb", "b"), ("b",)),
}


def main():
    d = paths.work("subspace", "whisper_wer", "splice", "audio")
    rows = []
    for uid, c in spliced_fleurs.clips().items():
        H = c["halves"]
        clips = {}
        for name, (spans, scored) in CLIPS.items():
            out = d / f"{uid}__{name}.wav"
            if not out.exists():
                y, _ = spliced_fleurs.input_audio([H[s] for s in spans])
                sf.write(str(out), y, spliced_fleurs.SR, subtype="FLOAT")
            clips[name] = {"spans": list(spans), "scored": list(scored)}
        rows.append(
            {
                "uid": uid,
                "code_a": c["lang_a"],
                "code_b": c["lang_b"],
                "halves": {
                    k: {
                        "code": h["lang"],
                        "words": [w["w"] for w in h["words"]],
                    }
                    for k, h in H.items()
                },
                "clips": clips,
            }
        )
    per = collections.Counter((r["code_a"], r["code_b"]) for r in rows)
    if len(rows) != 300 or len(per) != 30 or set(per.values()) != {10}:
        raise SystemExit(f"Expected 10 clips per ordered pair: {dict(per)}")
    out = paths.work("subspace", "whisper_wer", "splice", "items.jsonl")
    paths.write_jsonl(out, rows)
    print(f"{len(rows)} clips, {3 * len(rows)} inputs -> {out}")


if __name__ == "__main__":
    main()
