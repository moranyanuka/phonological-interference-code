"""Qualitative examples of WLE: one sentence, three models (tab:wle-examples).

Usage:
  python experiments/4_wle/07_examples.py [--items fr_145_0 es_0_3] [--words 2]

Conditions are those of tab:repair on SwitchLingua (lenient recall of the
unshared phonemes):

  recognizers  SEP = each span decoded alone, TOG = the whole recording,
               WLE = ``wle_w2`` (``experiments/1_interference`` and
               ``02_decode_switchlingua.py``). POWSM is its CTC head.
  TTS          SEP = ``lmspan``, TOG = ``base``, WLE = ``wle_span`` (span
               window), PhoneticXeus transcripts of four seeds read from
               ``work/tts/switchlingua/<arm>/spans.jsonl`` (written by
               ``tts/``); recall is averaged over seeds before the minimum.

A recording qualifies in a model when r_min(SEP) − r_min(TOG) ≥ 0.5 and
r_min(WLE) ≥ r_min(SEP) − 0.1; candidates qualify in all three models and are
ranked by the sum over models of min(SEP − TOG, WLE − TOG). The shown items are
picked from the candidates (``--items``). Per word of the losing span, the
score is the number of phonemes unshared to the partner language in TOG minus
in WLE (TTS seed 0); a word is shown when its score is positive in every model
and no model writes such a phoneme under SEP, best ``--words`` first.

``typical`` is, among recordings with r_min(SEP) > r_min(TOG), the number in
which WLE recovers at least half of the drop.

Writes ``results/examples.json`` (r_min per recording, model and condition;
the qualifying sets, candidates and ``typical``) and, since they quote the
sentences, ``work/wle/examples/{examples.json,examples_table.tex}``.
"""

import argparse
import pathlib
import re
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import interference
from phonint import paths
from phonint import phones
from phonint import recall
from phonint import stats
from phonint.data import switchlingua

MODELS = ("tts", "xeus", "powsm")
CONDS = ("sep", "tog", "wle")
TTS_ARMS = {"sep": "lmspan", "tog": "base", "wle": "wle_span"}
NAMES = {"tts": "TTS", "xeus": r"\pxeus{}", "powsm": r"\powsm{}"}
LANG = {
    "de": "German",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "it": "Italian",
    "ko": "Korean",
    "en": "English",
}
DROP, NEAR = 0.5, 0.1

TIPA = {
    "ɹ": r"\textturnr{}",
    "ʁ": "K",
    "ɪ": "I",
    "ʊ": "U",
    "ə": "@",
    "ɛ": "E",
    "ɑ": "A",
    "ɔ": "O",
    "æ": r"\ae{}",
    "ɾ": "R",
    "ʝ": r"\textctj{}",
    "ʃ": "S",
    "ʒ": "Z",
    "ŋ": "N",
    "β": "B",
    "ð": "D",
    "ɣ": "G",
    "ʎ": "L",
    "ɜ": "3",
    "ɐ": "5",
    "ʌ": "2",
    "ɒ": "6",
    "θ": "T",
    "ɡ": "g",
    "ɲ": r"\textltailn{}",
    "ɥ": "4",
    "ø": r"\o{}",
    "œ": r"\oe{}",
    "ʔ": "P",
    "χ": "X",
    "ɨ": "1",
    "ʉ": "0",
    "ʏ": "Y",
    "ɯ": "W",
    "ɕ": r"\textctc{}",
    "ʈ": r"\:t",
    "ɖ": r"\:d",
    "ɳ": r"\:n",
    "ɽ": r"\:r",
    "ɭ": r"\:l",
    "ʂ": r"\:s",
    "ɦ": r"\texthth{}",
    "ɻ": r"\:R",
}
PLAIN = set("abcdefhijklmnopqrstuvwxyz")
MODS = "ʰː˞̴̩̯͡"


def sides(langs):
    """The recording's two languages, English first."""
    return sorted(langs, key=lambda lang: lang != "en")


def recognizer(model, its, spec):
    """Per recording: ``{cond: (cell, spans)}`` for one recognizer."""
    d = paths.work("interference", "switchlingua", model, make=False)
    alone = {r["key"]: r["spans"] for r in paths.read_jsonl(d / "spans.jsonl")}
    whole = {r["key"]: r["phones"] for r in paths.read_jsonl(d / "whole.jsonl")}
    wle = {
        r["key"]: r["phones"]
        for r in paths.read_jsonl(
            paths.work("wle", "switchlingua", model, make=False)
            / "wle_w2.jsonl"
        )
    }
    out = {}
    for k in sorted(its):
        if k not in alone or not whole.get(k) or k not in wle:
            continue
        e, s = its[k], spec[its[k]["pair"]]
        conds = {
            "sep": alone[k],
            "tog": switchlingua.tog_spans(e, whole[k]),
            "wle": switchlingua.tog_spans(e, wle[k]),
        }
        out[k] = {}
        for c, sp in conds.items():
            t = switchlingua.recording_tiers(e, sp, s)
            out[k][c] = {
                "cell": interference.cell([t], list(s["unshared"])),
                "seeds": {0: sp if t is not None else None},
            }
    return out


def tts(its, spec):
    """Per recording: ``{cond: (cell, spans per seed)}`` for the TTS."""
    out = {}
    for c, arm in TTS_ARMS.items():
        store = {}
        for r in paths.read_jsonl(
            paths.work("tts", "switchlingua", arm, make=False) / "spans.jsonl"
        ):
            store.setdefault(r["key"], {})[r["seed"]] = r["spans"]
        for k, by_seed in store.items():
            if k not in its:
                continue
            e, s = its[k], spec[its[k]["pair"]]
            reps, seeds = [], {}
            for sd, sp in sorted(by_seed.items()):
                t = switchlingua.recording_tiers(e, sp, s)
                reps.append(t)
                seeds[sd] = sp if t is not None else None
            out.setdefault(k, {})[c] = {
                "cell": interference.cell(reps, list(s["unshared"])),
                "seeds": seeds,
            }
    return out


def side_recall(cond):
    c = cond and cond["cell"]
    return None if c is None else c["recall"]["lenient"]


def rmin(r):
    if not r or any(v is None for v in r.values()):
        return None
    return min(r.values())


def words_view(e, spans):
    """Per word: its reference phones and every token aligned to them."""
    g = switchlingua.gold(e)
    out, wi = [], 0
    for i, (lo, hi, lg) in enumerate(switchlingua.spans(e)):
        gold = g[lo:hi]
        hyp = phones.merge_hyp(list(spans[i]["phones"] or []))
        owner, ws, start = [], [], 0
        while start < len(gold):
            w = e["words"][wi]
            owner += [len(ws)] * len(w["phones"])
            ws.append({"w": w["w"], "lang": lg, "ref": w["phones"], "hyp": []})
            start += len(w["phones"])
            wi += 1
        for kind, gi, tok in phones.align(hyp, gold):
            if kind != "del":
                ws[owner[max(gi, 0)]]["hyp"].append(tok)
        out += ws
    return out


def partner_count(tokens, pset):
    return sum(1 for t in tokens if recall.fold(t) in pset)


def tipa_phone(p):
    """One phone symbol in tipa source; an unknown symbol is an error."""
    base, mods = "", []
    for ch in unicodedata.normalize("NFD", p):
        if unicodedata.combining(ch) or ch in MODS:
            mods.append(ch)
        elif ch in PLAIN:
            base += ch
        elif ch in TIPA:
            base += TIPA[ch]
        else:
            raise SystemExit(f"no tipa mapping for {ch!r} in {p!r}")
    out = base
    for m in mods:
        if m == "̃":
            out = r"\~{" + out + "}"
        elif m == "ʰ":
            out += r"\super{h}"
        elif m == "ː":
            out += ":"
        elif m == "˞":
            out += r"\textrhoticity{}"
        elif m == "̩":
            out = r"\s{" + out + "}"
        elif m == "̯":
            out = r"\textsubarch{" + out + "}"
        elif m not in ("͡", "̴"):
            raise SystemExit(f"no tipa mapping for U+{ord(m):04X} in {p!r}")
    return out


def tex_word(tokens, colour_set, bold_set=None):
    """A word in tipa; red where a phoneme is unshared to the partner."""
    if not tokens:
        return r"\textit{---}"
    parts = []
    for t in tokens:
        x, f = tipa_phone(t), recall.fold(t)
        if bold_set is not None and f in bold_set:
            x = r"\textbf{" + x + "}"
        if colour_set is not None and f in colour_set:
            x = r"\textcolor{red!75!black}{" + x + "}"
        parts.append(x)
    return r"\textipa{" + "".join(parts) + "}"


def sentence(e, words, lang, label, order):
    """The table's header row: the sentence with the shown words in bold."""
    text = e["text"].replace("’", "'")
    for ch in "&%$#_{}":
        text = text.replace(ch, "\\" + ch)
    for w in sorted(set(words), key=len, reverse=True):
        text, n = re.subn(
            rf"(?<!\w){re.escape(w)}(?!\w)", "\x00" + w + "\x01", text, count=1
        )
        if not n:
            raise SystemExit(f"shown word {w!r} not in the sentence")
    text = text.replace("\x00", r"\textbf{").replace("\x01", "}")
    langs = "--".join(LANG[x] for x in order)
    return (
        f"\\multicolumn{{6}}{{@{{}}p{{\\linewidth}}@{{}}}}{{({label})~"
        f"{LANG[lang]} words in a {langs} sentence: "
        f"\\textit{{{text}}}}} \\\\"
    )


def example(k, e, res, spec, n_words):
    """The shown words of one item, every model and condition."""
    views = {
        m: {
            c: {
                sd: words_view(e, sp)
                for sd, sp in res[k][m][c]["seeds"].items()
                if sp is not None
            }
            for c in CONDS
        }
        for m in MODELS
    }
    langs = sides(spec[e["pair"]]["unshared"])
    loss = {
        s: stats.seqsum(
            (side_recall(res[k][m]["sep"])[s] or 0)
            - (side_recall(res[k][m]["tog"])[s] or 0)
            for m in MODELS
        )
        for s in langs
    }
    side = max(langs, key=loss.get)
    partner = langs[1] if side == langs[0] else langs[0]
    pset = spec[e["pair"]]["unshared"][partner]

    def seed0(m, c):
        return views[m][c][0]

    ref = seed0("xeus", "sep")
    rank = []
    for i, w in enumerate(ref):
        if w["lang"] != side:
            continue
        per = [
            partner_count(seed0(m, "tog")[i]["hyp"], pset)
            - partner_count(seed0(m, "wle")[i]["hyp"], pset)
            for m in MODELS
        ]
        clean = all(
            partner_count(seed0(m, "sep")[i]["hyp"], pset) == 0 for m in MODELS
        )
        if clean and all(x > 0 for x in per):
            rank.append((-sum(per), i))
    idx = sorted(r[-1] for r in sorted(rank)[:n_words])
    seeds = {
        ref[i]["w"]: {
            c: sum(
                1
                for v in views["tts"][c].values()
                if partner_count(v[i]["hyp"], pset)
            )
            for c in CONDS
        }
        for i in idx
    }
    shown = {
        "pair": e["pair"],
        "losing_side": side,
        "word_index": idx,
        "tts_seeds_with_partner_phone": seeds,
        "words": {
            m: {
                c: {
                    str(sd): [v[i] for i in idx]
                    for sd, v in views[m][c].items()
                }
                for c in CONDS
            }
            for m in MODELS
        },
    }
    rows = []
    own = spec[e["pair"]]["unshared"][side]
    for m in MODELS:
        for n, i in enumerate(idx):
            cells = [tex_word(seed0(m, c)[i]["hyp"], pset) for c in CONDS]
            r = tex_word(ref[i]["ref"], None, bold_set=own)
            lab = NAMES[m] if n == 0 else ""
            rows.append(
                f"{lab} & \\textit{{{ref[i]['w']}}} & {r} & "
                + " & ".join(cells)
                + r" \\"
            )
        if m != MODELS[-1]:
            rows.append(r"\addlinespace[3pt]")
    return shown, [ref[i]["w"] for i in idx], side, rows


TEX_HEAD = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{@{}llllll@{}}
\toprule
Model & Word & Reference & \textsc{sep} & \textsc{tog} & WLE \\
"""
TEX_TAIL = r"""
\bottomrule
\end{tabular}
\caption{\textbf{Examples of WLE.} Each model's transcript of the words in bold when it processes each span alone (\textsc{sep}), the whole utterance (\textsc{tog}), and the whole utterance with WLE. For the TTS model, WLE uses the span window, and the transcript is \pxeus{}'s reading of the synthesized span (first sampling seed). In the reference, the unshared phonemes of the word's own language are in bold. In the transcripts, phonemes that only the other language uses are in \textcolor{red!75!black}{red}.}
\label{tab:wle-examples}
\end{table}
"""  # noqa: E501


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", nargs="*", default=["fr_145_0", "es_0_3"])
    ap.add_argument("--words", type=int, default=2)
    a = ap.parse_args()

    its = switchlingua.items()
    spec = switchlingua.unshared(its)
    res = {}
    for m in ("xeus", "powsm"):
        for k, v in recognizer(m, its, spec).items():
            res.setdefault(k, {})[m] = v
    for k, v in tts(its, spec).items():
        res.setdefault(k, {})["tts"] = v

    tab = {m: {} for m in MODELS}
    for k, v in sorted(res.items()):
        for m in MODELS:
            x = tuple(rmin(side_recall(v.get(m, {}).get(c))) for c in CONDS)
            if None not in x:
                tab[m][k] = x
    for m in MODELS:
        s, t, w = (
            stats.seqsum(x[i] for x in tab[m].values()) for i in range(3)
        )
        n = len(tab[m])
        print(
            f"{m}: n = {n}, SEP {s / n:.3f} TOG {t / n:.3f} WLE {w / n:.3f}, "
            f"Δ {(s - t) / n:.3f} -> {(s - w) / n:.3f}"
        )

    qual = {
        m: {
            k
            for k, (s, t, w) in tab[m].items()
            if s - t >= DROP and w >= s - NEAR
        }
        for m in MODELS
    }
    cands = sorted(
        set.intersection(*qual.values()),
        key=lambda k: (
            -stats.seqsum(
                min(tab[m][k][0] - tab[m][k][1], tab[m][k][2] - tab[m][k][1])
                for m in MODELS
            )
        ),
    )
    typical = {}
    for m in MODELS:
        drop = [x for x in tab[m].values() if x[0] - x[1] > 0]
        typical[m] = (
            sum(1 for s, t, w in drop if w - t >= 0.5 * (s - t)),
            len(drop),
        )
    for k in a.items:
        if k not in cands:
            raise SystemExit(f"--items {k}: not a candidate")
    print(f"{len(cands)} candidates: {', '.join(cands)}")
    for m, (n, d) in typical.items():
        print(f"  {m}: WLE recovers half the drop in {n}/{d} ({n / d:.0%})")

    shown, blocks = {}, []
    for k in a.items:
        e = its[k]
        shown[k], words, side, rows = example(k, e, res, spec, a.words)
        order = [lg for _, _, lg in switchlingua.spans(e)]
        head = sentence(e, words, side, chr(97 + len(blocks)), order)
        blocks.append(
            "\n".join([r"\midrule", head, r"\addlinespace[2pt]", *rows])
        )

    paths.write_json(
        paths.results("4_wle") / "examples.json",
        {
            "rule": {"drop": DROP, "near": NEAR},
            "qualify": {m: sorted(q) for m, q in qual.items()},
            "candidates": cands,
            "typical": typical,
            "r_min": {
                m: {k: list(x) for k, x in tab[m].items()} for m in MODELS
            },
        },
    )
    dst = paths.work("wle", "examples")
    paths.write_json(dst / "examples.json", shown)
    (dst / "examples_table.tex").write_text(
        TEX_HEAD + "\n".join(blocks) + TEX_TAIL, encoding="utf-8"
    )
    print(f"-> {dst}/examples_table.tex")


if __name__ == "__main__":
    main()
