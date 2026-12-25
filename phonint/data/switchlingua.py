"""The SwitchLingua subset: 288 recordings, English with de/es/fr/hi/it/ko.

``metadata/switchlingua_v2.json`` holds per recording the pair, the source file
and its hash, the sentence, its words with a language tag and IPA each, and the
language runs ``(start, end, lang)`` in seconds, cut at the switch on
forced-aligner word times. The audio comes from the gated source dataset
(``scripts/fetch_switchlingua.py``).
"""

import collections

from phonint import interference
from phonint import paths
from phonint import phones
from phonint import recall

META = paths.METADATA / "switchlingua_v2.json"


def items():
    return paths.read_json(META)["items"]


def gold(e):
    return [p for w in e["words"] for p in w["phones"]]


def spans(e):
    """Returns ``[lo, hi, lang]`` per language run of the reference."""
    return phones.spans_of(e["words"])


def unshared(its=None, min_count=recall.MIN_COUNT):
    """Returns ``{pair: spec}`` counted over every recording of each pair."""
    its = its or items()
    counts = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    for e in its.values():
        for w in e["words"]:
            counts[e["pair"]][w["lang"]].update(
                recall.fold(p) for p in w["phones"]
            )
    out = {}
    for pair, by in sorted(counts.items()):
        a, b = pair.split("-")
        out[pair] = recall.unshared_sets({a: by[a], b: by[b]}, min_count)
    return out


def source_path(e):
    return paths.data("switchlingua", "source", e["audio"])


def span_audio_path(key, i):
    return paths.data("switchlingua", "spans", f"{key}__{i}.wav")


def tog_spans(e, whole):
    """Reads each span off a whole transcript (per-language for tags)."""
    g = gold(e)
    out = []
    for lo, hi, lang in spans(e):
        w = whole[lang] if isinstance(whole, dict) else whole
        out.append(
            {
                "lang": lang,
                "phones": phones.span_transcript(
                    g, phones.merge_hyp(w), lo, hi
                ),
            }
        )
    return out


def recording_tiers(e, span_list, spec):
    """`interference.recording_tiers` of one decode, or None on a mismatch."""
    runs = spans(e)
    if len(span_list) != len(runs) or any(
        s["lang"] != r[2] for s, r in zip(span_list, runs, strict=True)
    ):
        return None
    g = gold(e)
    return interference.recording_tiers(
        [
            (lg, g[lo:hi], s["phones"])
            for s, (lo, hi, lg) in zip(span_list, runs, strict=True)
        ],
        spec,
    )
