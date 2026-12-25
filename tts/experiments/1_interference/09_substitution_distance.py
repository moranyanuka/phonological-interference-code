"""How far the TTS moves an unshared phoneme it loses to the other language.

Usage:
  python tts/experiments/1_interference/09_substitution_distance.py

The measure of ``experiments/1_interference/07_substitution_distance.py``
(PanPhon distance of each added substitution against the distance to the
other language's nearest phoneme; its functions are loaded from there) on the
TTS transcripts that ``03_transcribe_switchlingua.py`` and
``07_transcribe_spliced.py`` write. The substitutions of a half are summed
over the seeds whose transcripts are all present and weighted by one over
their number, so a cell counts as one transcript; a half counts only when both
of its cells have at least one such seed. Cells: Spliced FLEURS same to
tog, SwitchLingua SEP (``lmspan``) to TOG (``base``). Intervals: 2,000-draw
percentile bootstrap over clips or conversations.

Writes ``results/substitution_distance_tts.json``.
"""

import importlib.util
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

import numpy as np
from phonint_tts import paths as tpaths
from phonint_tts import switch

from phonint import paths
from phonint.data import spliced_fleurs
from phonint.data import switchlingua

SECTION = "1_interference"
SEEDS = (0, 1, 2, 3)
CORE = (
    tpaths.TTS_DIR.parent
    / "experiments"
    / "1_interference"
    / "07_substitution_distance.py"
)


def core():
    spec = importlib.util.spec_from_file_location("substitution_distance", CORE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def render_key(h, src, seed):
    """The transcript key of half ``h`` in one generation."""
    if src is None:
        return f"sep__{h['key']}_s{seed}"
    i = [x["key"] for x in src].index(h["key"])
    return f"two__{spliced_fleurs.whole_key(src)}_s{seed}__{i}"


def spliced_rows(sd):
    store = {
        r["name"]: r["phones"]
        for r in paths.read_jsonl(
            tpaths.work("spliced", make=False) / "transcripts.jsonl"
        )
    }
    cs = spliced_fleurs.clips()
    spec = spliced_fleurs.unshared(cs)
    cells = sd.CELLS["spliced"]
    rows = []
    for uid, c in cs.items():
        s = spec[spliced_fleurs.pair_key(c["lang_a"], c["lang_b"])]
        inputs = {cell: spliced_fleurs.cell_inputs(c, cell) for cell in cells}
        for i, side in enumerate(spliced_fleurs.SIDES):
            acc = {}
            for cell in cells:
                n, spans = 0, []
                for seed in SEEDS:
                    hyps = [
                        store.get(render_key(h, src, seed))
                        for _, h, src in inputs[cell]
                    ]
                    if any(x is None for x in hyps):
                        continue
                    h = inputs[cell][i][1]
                    spans.append(
                        (h["phones"], hyps[i], s["unshared"][h["lang"]])
                    )
                    n += 1
                acc[cell] = (n, spans)
            if not all(n for n, _ in acc.values()):
                continue
            lang = inputs[cells[0]][i][1]["lang"]
            for cell, (n, spans) in acc.items():
                rows.append(
                    (
                        uid,
                        lang,
                        spliced_fleurs.partner(c, side),
                        cell,
                        sd.tally(spans),
                        n,
                    )
                )
    return rows, spec


def switchlingua_rows(sd):
    its = switchlingua.items()
    spec = switchlingua.unshared(its)
    cells = dict(zip(("lmspan", "base"), sd.CELLS["switchlingua"], strict=True))
    store = {arm: switch.read_spans(arm) for arm in cells}
    rows = []
    for k in sorted(its):
        e = its[k]
        runs = switchlingua.spans(e)
        g = switchlingua.gold(e)
        s = spec[e["pair"]]
        acc = {
            lang: {c: [0, []] for c in cells.values()} for lang in s["unshared"]
        }
        for arm, cell in cells.items():
            for _, sp in sorted(store[arm].get(k, {}).items()):
                if len(sp) != len(runs) or any(
                    x["lang"] != r[2] or x["phones"] is None
                    for x, r in zip(sp, runs, strict=True)
                ):
                    continue
                for lang in s["unshared"]:
                    sel = [
                        (g[lo:hi], x["phones"], s["unshared"][lang])
                        for x, (lo, hi, lg) in zip(sp, runs, strict=True)
                        if lg == lang
                    ]
                    if not sel:
                        continue
                    acc[lang][cell][0] += 1
                    acc[lang][cell][1] += [t for t in sel if t[0]]
        for lang in sorted(acc):
            if not all(n for n, _ in acc[lang].values()):
                continue
            other = next(x for x in s["unshared"] if x != lang)
            for c, (n, spans) in acc[lang].items():
                rows.append(
                    (sd.conversation_of(k), lang, other, c, sd.tally(spans), n)
                )
    return rows, spec


def weighted_sums(sd):
    """``cluster_sums`` of the core script with each row weighted 1 / n."""

    def cluster_sums(rows, inv, dist, cells):
        groups = sorted({r[0] for r in rows})
        gix = {g: i for i, g in enumerate(groups)}
        out = {
            k: {c: np.zeros((len(groups), len(sd.STATS))) for c in cells}
            for k in ("all", "vowel", "consonant")
        }
        for group, lang, other, cell, subs, n_reps in rows:
            inv_b = inv[(lang, other)]
            w = 1.0 / n_reps
            for g, rs in subs.items():
                nn = min(dist(g, t) for t in inv_b)
                kinds = ("all", "vowel" if dist.is_vowel(g) else "consonant")
                for s, n in rs.items():
                    v = np.zeros(len(sd.STATS))
                    if s == sd.DEL:
                        v[4] = n * w
                    elif s in inv_b and s != g:
                        d = dist(g, s)
                        v[:4] = (
                            n * w,
                            d * n * w,
                            nn * n * w,
                            (d == nn) * n * w,
                        )
                    else:
                        continue
                    for k in kinds:
                        out[k][cell][gix[group]] += v
        return out, len(groups)

    return cluster_sums


def inventories(spec):
    inv = {}
    for s in spec.values():
        a, b = s["inventory"]
        inv[(a, b)] = sorted(s["inventory"][b])
        inv[(b, a)] = sorted(s["inventory"][a])
    return inv


def main():
    sd = core()
    sd.cluster_sums = weighted_sums(sd)
    dist = sd.Dist()
    res = {}
    for name, read in (
        ("spliced", spliced_rows),
        ("switchlingua", switchlingua_rows),
    ):
        rows, spec = read(sd)
        blk = sd.model_block(rows, inventories(spec), dist, sd.CELLS[name])
        res[name] = {"cells": list(sd.CELLS[name]), "tts": blk}
        a = blk["all"]
        print(
            f"{name} tts: added {a['added_distance']['value']:.2f} "
            f"{a['added_distance']['ci']}, nearest "
            f"{a['nearest_distance']['value']:.2f}, share "
            f"{a['share_nearest']['value']:.2f}"
        )
    p = paths.write_json(
        tpaths.results(SECTION) / "substitution_distance_tts.json", res
    )
    print(f"-> {p}")


if __name__ == "__main__":
    main()
