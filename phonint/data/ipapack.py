"""The probe's IPAPack++ set: 21,800 utterances in 16 languages.

Each language draws 1,000 training utterances from every corpus IPAPack++ has
for it (Common Voice, MLS or LibriSpeech, FLEURS train) and 200 test
utterances per corpus. Real speakers are disjoint between train and test; the
FLEURS test rows come from ``anyspeech/fleurs_ipa``, whose speakers are
disjoint from FLEURS train. ``metadata/ipapack_manifest.jsonl.gz`` holds one
row per utterance; ``scripts/fetch_ipapack.py`` writes the audio.

``boot_key`` is the bootstrap cluster of a row: its speaker, or for FLEURS a
speaker-embedding cluster of its voice.
"""

import functools
import gzip
import json

from phonint import audio
from phonint import paths

MANIFEST = paths.METADATA / "ipapack_manifest.jsonl.gz"
SOURCES = paths.METADATA / "ipapack_sources.json"
MODELS = ("powsm", "xeus", "whisper")
SR = 16000


@functools.cache
def _manifest():
    with gzip.open(MANIFEST, "rt", encoding="utf-8") as f:
        return tuple(json.loads(line) for line in f)


def manifest():
    """Returns every row, as a list of dicts."""
    return [dict(r) for r in _manifest()]


def rows(split=None, lang=None):
    return [
        r
        for r in manifest()
        if (split is None or r["split"] == split)
        and (lang is None or r["lang"] == lang)
    ]


def by_utt():
    return {r["utt"]: r for r in manifest()}


LANGS = tuple(sorted({r["lang"] for r in _manifest()}))


def sources():
    return paths.read_json(SOURCES)


def audio_path(row):
    return paths.data("ipapack", "audio", row["lang"], f"{row['utt']}.flac")


def load(row):
    """Returns ``(wav, 16000)``, float32."""
    wav, sr = audio.load(audio_path(row))
    if sr != SR:
        raise ValueError(f"{row['utt']}: {sr} Hz")
    return wav, sr


def frames(model):
    """Returns the probe's frame index ``[(utt, frame, phone)]`` for a model.

    Rows are in activation order. POWSM and PhoneticXeus frames were drawn
    from each utterance's CTC forced alignment of ``phones_ctc`` (at most 10
    per utterance, at most 2 per phone); Whisper reads POWSM's frames at its
    own frame ``2j + 1``, the same time to 10 ms.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}.")
    out = []
    p = paths.METADATA / f"probe_frames_{model}.tsv.gz"
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            utt, frame, phone = line.rstrip("\n").split("\t")
            out.append((utt, int(frame), phone or None))
    return out
