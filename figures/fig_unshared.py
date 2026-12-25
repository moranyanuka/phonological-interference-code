"""Appendix table tab:unsharedfull: the unshared phoneme sets of every pair.

One block per dataset, one row per language pair, one cell per side: the
side's unshared phonemes (at least 3 occurrences in its references, none in
the other language's), most frequent first, each with its reference count as
a subscript. The sets belong to the references alone: SwitchLingua's are
counted from ``metadata/switchlingua_v2.json``, Spliced FLEURS's are read from
the ``unshared`` block of the scored results.

Usage:
  python figures/fig_unshared.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import style

from phonint.data import switchlingua

TIPA = {
    "æ": r"\ae{}",
    "ç": r"\c{c}",
    "ð": "D",
    "ø": r"\o{}",
    "ŋ": "N",
    "œ": r"\oe{}",
    "ɐ": "5",
    "ɑ": "A",
    "ɔ": "O",
    "ɕ": "C",
    "ɖ": r"\:d",
    "ə": "@",
    "ɡ": "g",
    "ɪ": "I",
    "ɯ": "W",
    "ɲ": r"\textltailn{}",
    "ɳ": r"\:n",
    "ɹ": r"\*r",
    "ɾ": "R",
    "ʁ": "K",
    "ʂ": r"\:s",
    "ʃ": "S",
    "ʈ": r"\:t",
    "ʊ": "U",
    "ʋ": "V",
    "ʌ": "2",
    "ʎ": "L",
    "ʏ": "Y",
    "ʑ": r"\textctz{}",
    "ʒ": "Z",
    "ʝ": "J",
    "θ": "T",
    "ʰ": r"\super{h}",
}
WHOLE = {"ə˞": r"\textrhookschwa{}", "l̴": r"\textltilde{}"}
NAMES = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ko": "Korean",
}


def tipa(sym):
    if sym in WHOLE:
        return WHOLE[sym]
    out = []
    for c in sym:
        if c in TIPA:
            out.append(TIPA[c])
        elif c.isascii() and c.isalpha():
            out.append(c)
        else:
            raise SystemExit(f"no tipa for {c!r} (U+{ord(c):04X}) in {sym!r}")
    return "".join(out)


def cell(counts):
    items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return " ".join(
        rf"\ipa{{{tipa(s)}}}\textsubscript{{{n}}}" for s, n in items
    )


def _rows(sets):
    """``[(A, B, counts of A, counts of B)]``, English first, then by name."""
    rows = []
    for pair, counts in sets.items():
        a, b = sorted(
            pair.split("-"), key=lambda x: (NAMES[x] != "English", NAMES[x])
        )
        rows.append((NAMES[a], NAMES[b], counts[a], counts[b]))
    return sorted(rows, key=lambda r: (r[0] != "English", r[0], r[1]))


def switchlingua_sets():
    spec = switchlingua.unshared()
    return {pair: s["counts"] for pair, s in spec.items()}


def spliced_sets():
    p = style.results(
        "experiments", "1_interference", "results", "spliced_xeus.json"
    )
    return json.loads(p.read_text(encoding="utf-8"))["unshared"]


def table(blocks):
    out = [
        r"\begin{tabular}{@{}l p{0.41\linewidth} p{0.41\linewidth}@{}}",
        r"\toprule",
        r"Pair (A--B) & Only in A & Only in B \\",
    ]
    for title, rows in blocks:
        out += [
            r"\midrule",
            rf"\multicolumn{{3}}{{@{{}}l}}{{\textit{{{title}}}}} \\",
        ]
        for a, b, ca, cb in rows:
            assert ca and cb and not set(ca) & set(cb), (a, b)
            out.append(rf"{a}--{b} & {cell(ca)} & {cell(cb)} \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    blocks = [
        ("SwitchLingua", _rows(switchlingua_sets())),
        ("Spliced FLEURS", _rows(spliced_sets())),
    ]
    style.OUT.mkdir(parents=True, exist_ok=True)
    p = style.OUT / "unshared_table.tex"
    p.write_text(table(blocks), encoding="utf-8")
    print(f"-> {p}")


if __name__ == "__main__":
    main()
