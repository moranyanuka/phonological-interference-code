"""Spliced FLEURS: 300 clips of two monolingual FLEURS test halves.

Six languages (en, de, es, hi, it, ko), all 30 ordered pairs, 10 clips each.
A clip ``a | b`` joins a half of language A that ends an utterance (``pos``
``A``) to a half of language B that starts one (``pos`` ``B``). Each scored
half also has a same-language partner from another voice and sentence: ``pa``
(language A, ``pos`` ``B``) and ``pb`` (language B, ``pos`` ``A``). Halves are
3 to 5 s; each is cut at a word boundary and carries the IPA of its words.

Cells, per clip:
  sep: each scored half alone.
  tog: ``a | b``, both halves in one input.
  same: ``a | pa`` and ``pb | b``, each half beside its own language.

``metadata/spliced_fleurs.json`` holds the utterances (FLEURS file, sample
count, hash of the prepared 16-bit audio), the halves (utterance, sample range
``[lo, hi)``, words with IPA, hash of the faded float32 half) and the clips.
``scripts/build_spliced_fleurs.py`` writes the prepared utterances to
``$PI_DATA/spliced_fleurs/audio/<lang>/<utt>.flac``.
"""

import collections
import functools

import numpy as np

from phonint import paths
from phonint import phones
from phonint import recall

META = paths.METADATA / "spliced_fleurs.json"
SR = 16000
LANGS = ("en", "de", "es", "hi", "it", "ko")
CELLS = ("sep", "same", "tog")
SIDES = ("a", "b")


@functools.lru_cache(maxsize=1)
def meta():
    return paths.read_json(META)


def halves():
    """Returns ``{half key: half}``; a half has ``key`` and ``phones`` added."""
    out = {}
    for k, h in meta()["halves"].items():
        out[k] = {
            "key": k,
            **h,
            "phones": [p for w in h["words"] for p in w["phones"]],
        }
    return out


def clips():
    """Returns ``{clip id: clip}`` with ``halves`` resolved to half records."""
    hs = halves()
    return {
        uid: {
            "uid": uid,
            "lang_a": c["lang_a"],
            "lang_b": c["lang_b"],
            "halves": {k: hs[c[k]] for k in ("a", "b", "pa", "pb")},
        }
        for uid, c in meta()["clips"].items()
    }


def pair_key(x, y):
    return "-".join(sorted((x, y)))


def partner(clip, side):
    return clip["lang_b"] if side == "a" else clip["lang_a"]


def cell_inputs(clip, cell):
    """Returns ``[(side, scored half, input halves or None)]`` for one cell.

    ``None`` means the half is processed alone; otherwise the scored half is
    read out of the listed halves joined in order.
    """
    a, b, pa, pb = (clip["halves"][k] for k in ("a", "b", "pa", "pb"))
    if cell == "sep":
        return [("a", a, None), ("b", b, None)]
    if cell == "tog":
        return [("a", a, (a, b)), ("b", b, (a, b))]
    if cell == "same":
        return [("a", a, (a, pa)), ("b", b, (pb, b))]
    raise ValueError(cell)


def whole_key(hs):
    """Returns the key of a joined input: its halves' keys joined by ``+``."""
    return "+".join(h["key"] for h in hs)


def decode_jobs(cs=None):
    """Every distinct input of the given clips.

    Returns:
      Sorted ``[(section, key, halves)]``: section ``alone`` for a half by
      itself, ``whole`` for two halves joined.
    """
    out = {}
    for c in (cs or clips()).values():
        for cell in CELLS:
            for _, h, src in cell_inputs(c, cell):
                if src is None:
                    out[("alone", h["key"])] = [h]
                else:
                    out[("whole", whole_key(src))] = list(src)
    return [(s, k, hs) for (s, k), hs in sorted(out.items())]


def audio_path(utt):
    u = meta()["utterances"][utt]
    return paths.data("spliced_fleurs", "audio", u["lang"], f"{utt}.flac")


def _fade(n):
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))).astype(np.float32)


def half_audio(h):
    """Returns the half's samples (float32, 16 kHz), faded 5 ms at each end."""
    import soundfile as sf

    y, sr = sf.read(
        audio_path(h["utt"]), dtype="float32", start=h["lo"], stop=h["hi"]
    )
    if sr != SR or y.ndim != 1 or len(y) != h["hi"] - h["lo"]:
        raise ValueError(f"{h['key']}: unexpected audio {y.shape} at {sr} Hz")
    y = y.copy()
    f = _fade(int(round(meta()["fade_sec"] * SR)))
    y[: len(f)] *= f
    y[-len(f) :] *= f[::-1]
    return y


def input_audio(hs):
    """Returns ``(samples, [start sample of each half])`` for halves joined."""
    ys = [half_audio(h) for h in hs]
    starts = list(np.cumsum([0] + [len(y) for y in ys[:-1]]))
    return np.concatenate(ys), [int(s) for s in starts]


def unshared(cs=None, min_count=recall.MIN_COUNT):
    """Returns ``{pair: spec}`` (`recall.unshared_sets`) per unordered pair.

    Counted once per distinct half over every half (scored and partner) of the
    pair's clips in both orders.
    """
    by = collections.defaultdict(dict)
    for c in (cs or clips()).values():
        pk = pair_key(c["lang_a"], c["lang_b"])
        for h in c["halves"].values():
            by[pk][h["key"]] = h
    out = {}
    for pk, hs in sorted(by.items()):
        x, y = pk.split("-")
        counts = {x: collections.Counter(), y: collections.Counter()}
        for h in hs.values():
            counts[h["lang"]].update(recall.fold(p) for p in h["phones"])
        out[pk] = recall.unshared_sets(counts, min_count)
    return out


def decodes(model):
    """Returns the stored decodes ``{"alone": {...}, "whole": {...}}``."""
    d = paths.work("interference", "spliced", model, make=False)
    return paths.read_json(d / "decodes.json")


def _read_off(h, src, whole):
    if isinstance(whole, dict):
        whole = whole[h["lang"]]
    if not whole:
        return None
    gold = src[0]["phones"] + src[1]["phones"]
    n1 = len(src[0]["phones"])
    lo, hi = (0, n1) if src[0]["key"] == h["key"] else (n1, len(gold))
    return phones.span_transcript(gold, phones.merge_hyp(whole), lo, hi)


def transcripts(store, clip, cell):
    """Returns ``[(side, scored half, phones)]`` for one cell.

    A half in a joined input is read off the whole transcript by alignment
    (under its own language's tag for a per-tag decode). An empty or failed
    whole-input decode gives None.
    """
    out = []
    for side, h, src in cell_inputs(clip, cell):
        if src is None:
            hyp = store["alone"][h["key"]]
        else:
            w = store["whole"][whole_key(src)]
            hyp = None if w is None else _read_off(h, src, w)
        out.append((side, h, hyp))
    return out


def empty_decodes(store, cs):
    """Returns the empty whole-input decodes as ``<clip> tog|same <side>``."""
    out = set()
    for uid, c in cs.items():
        for cell in ("same", "tog"):
            for side, _, src in cell_inputs(c, cell):
                w = store["whole"][whole_key(src)]
                vs = w.values() if isinstance(w, dict) else [w]
                if any(v == [] for v in vs):
                    out.add(
                        f"{uid} tog" if cell == "tog" else f"{uid} same {side}"
                    )
    return sorted(out)
