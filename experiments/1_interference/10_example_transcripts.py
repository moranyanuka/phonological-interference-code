"""PhoneticXeus's SEP and TOG transcripts of the spans drawn in fig:examples.

Usage:
  python experiments/1_interference/10_example_transcripts.py

Reads the ``xeus`` decodes of both sets and writes
``results/example_transcripts.json``: per example the dataset, the item, the
scored span (its language on SwitchLingua, its side on Spliced FLEURS), its
reference phones, and the transcript of that span in SEP and TOG, read off
the whole-input decode as the scorers read it. SEP is the span alone on
SwitchLingua and the half beside a same-language half (``same``) on Spliced
FLEURS.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint.data import spliced_fleurs
from phonint.data import switchlingua

MODEL = "xeus"
SWITCHLINGUA = [("fr_8_0", "en")]
SPLICED = [("es__german__02", "b")]


def switchlingua_examples():
    its = switchlingua.items()
    d = paths.work("interference", "switchlingua", MODEL, make=False)
    keys = {k for k, _ in SWITCHLINGUA}
    alone = {
        r["key"]: r["spans"]
        for r in paths.read_jsonl(d / "spans.jsonl")
        if r["key"] in keys
    }
    whole = {
        r["key"]: r["phones"]
        for r in paths.read_jsonl(d / "whole.jsonl")
        if r["key"] in keys
    }
    out = []
    for key, lang in SWITCHLINGUA:
        e = its[key]
        runs = switchlingua.spans(e)
        idx = [i for i, (_, _, lg) in enumerate(runs) if lg == lang]
        assert len(idx) == 1, f"{key}: {len(idx)} spans in {lang}"
        i = idx[0]
        lo, hi, _ = runs[i]
        sep, tog = alone[key][i], switchlingua.tog_spans(e, whole[key])[i]
        assert sep["lang"] == tog["lang"] == lang
        out.append(
            {
                "set": "switchlingua",
                "item": key,
                "lang": lang,
                "span": i,
                "gold": switchlingua.gold(e)[lo:hi],
                "sep": sep["phones"],
                "tog": tog["phones"],
            }
        )
    return out


def spliced_examples():
    cs = spliced_fleurs.clips()
    store = spliced_fleurs.decodes(MODEL)
    out = []
    for uid, side in SPLICED:
        c = cs[uid]
        hyp = {}
        for name, cell in (("sep", "same"), ("tog", "tog")):
            ((_, h, phones),) = [
                t
                for t in spliced_fleurs.transcripts(store, c, cell)
                if t[0] == side
            ]
            assert phones, f"{uid} {cell}: empty decode"
            hyp[name] = phones
        out.append(
            {
                "set": "spliced",
                "item": uid,
                "lang": c["halves"][side]["lang"],
                "side": side,
                "gold": c["halves"][side]["phones"],
                **hyp,
            }
        )
    return out


def main():
    out = {
        "model": MODEL,
        "examples": switchlingua_examples() + spliced_examples(),
    }
    p = paths.write_json(
        paths.results("1_interference") / "example_transcripts.json", out
    )
    print(f"{len(out['examples'])} examples -> {p}")


if __name__ == "__main__":
    main()
