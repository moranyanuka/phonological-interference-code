"""How far an unshared phoneme moves when the other language replaces it.

Usage:
  python experiments/1_interference/07_substitution_distance.py

At every unshared reference position the scorer's alignment gives the symbol
the transcript wrote there (or a deletion). A substitution by a phoneme of the
other language's reference inventory counts; its distance is PanPhon's
weighted feature edit distance to the reference phoneme. Over the
substitutions the other language adds (Spliced FLEURS: same to tog;
SwitchLingua: SEP to TOG):

  added_distance       mean distance of the added substitutions.
  nearest_distance     the same mean had each gone to the other language's
                       phoneme closest to the reference phoneme.
  share_nearest        share of the added substitutions that are a closest one.
  base_distance        mean distance of the substitutions in the base cell.
  added_substitutions, added_deletions   the added counts.

Intervals: 2,000-draw percentile bootstrap over clips (Spliced FLEURS) or
conversations (SwitchLingua), also by vowel and consonant reference phonemes.
Writes ``results/substitution_distance_{spliced,switchlingua}.json``.
"""

import collections
import importlib.util
import pathlib
import sys
import unicodedata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from phonint import paths
from phonint import phones
from phonint import recall
from phonint.data import spliced_fleurs
from phonint.data import switchlingua

HERE = pathlib.Path(__file__).resolve().parent
MODELS = {
    "spliced": ("powsm", "powsm_att", "xeus"),
    "switchlingua": ("powsm_att", "xeus"),
}
CELLS = {"spliced": ("same", "tog"), "switchlingua": ("sep", "tog")}
DEL = "∅"
BOOT = 2000
SEED = (20260920, 7)
STATS = ("loss", "dist", "near", "at_near", "dele")


def subs_of(gold, hyp, unshared):
    """Returns ``[(reference, realized or DEL)]`` at the unshared positions."""
    realized, _ = phones.columns(list(gold), phones.merge_hyp(list(hyp)))
    out = []
    for g, r in zip(gold, realized, strict=True):
        gf = recall.fold(g)
        if gf in unshared:
            out.append((gf, DEL if r is None else recall.fold(r)))
    return out


def tally(spans):
    """Sums ``{reference: {realized: n}}`` over ``[(gold, hyp, unshared)]``."""
    acc = collections.defaultdict(collections.Counter)
    for gold, hyp, un in spans:
        for g, r in subs_of(gold, hyp, un):
            acc[g][r] += 1
    return acc


def spliced_rows(model):
    """Rows ``(group, lang, partner, cell, subs)`` per clip half and cell."""
    store = spliced_fleurs.decodes(model)
    cs = spliced_fleurs.clips()
    spec = spliced_fleurs.unshared(cs)
    rows = []
    for uid, c in cs.items():
        s = spec[spliced_fleurs.pair_key(c["lang_a"], c["lang_b"])]
        by = {
            cell: spliced_fleurs.transcripts(store, c, cell)
            for cell in CELLS["spliced"]
        }
        if any(h is None for t in by.values() for _, _, h in t):
            continue
        for i, side in enumerate(spliced_fleurs.SIDES):
            for cell, t in by.items():
                _, h, hyp = t[i]
                rows.append(
                    (
                        uid,
                        h["lang"],
                        spliced_fleurs.partner(c, side),
                        cell,
                        tally([(h["phones"], hyp, s["unshared"][h["lang"]])]),
                    )
                )
    return rows, spec


def conversation_of(key):
    """Returns the conversation of a recording, ``fr_19_11`` -> ``fr_19``."""
    parts = key.split("_")
    if len(parts) >= 3 and parts[-1].isdigit():
        return "_".join(parts[:-1])
    return key


def switchlingua_rows(model):
    p = HERE / "03_score_switchlingua.py"
    spec_ = importlib.util.spec_from_file_location("score_sl", p)
    sc = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(sc)
    its = switchlingua.items()
    spec = switchlingua.unshared(its)
    conds = dict(
        zip(CELLS["switchlingua"], sc.conditions(model, its), strict=True)
    )
    rows = []
    for k in sorted(set(conds["sep"]) & set(conds["tog"])):
        e = its[k]
        runs = switchlingua.spans(e)
        g = switchlingua.gold(e)
        ok = all(
            len(conds[c][k]) == len(runs)
            and all(
                sp["lang"] == r[2] and sp["phones"] is not None
                for sp, r in zip(conds[c][k], runs, strict=True)
            )
            for c in conds
        )
        if not ok:
            continue
        s = spec[e["pair"]]
        for lang in sorted(s["unshared"]):
            other = next(x for x in s["unshared"] if x != lang)
            for c in CELLS["switchlingua"]:
                spans = [
                    (g[lo:hi], sp["phones"], s["unshared"][lang])
                    for sp, (lo, hi, lg) in zip(conds[c][k], runs, strict=True)
                    if lg == lang and hi > lo
                ]
                rows.append((conversation_of(k), lang, other, c, tally(spans)))
    return rows, spec


class Dist:
    """PanPhon weighted feature edit distance between two single segments.

    The fold strips the tie bar, so affricates (tʃ, ts, pf) get it back; a
    segment PanPhon lacks with aspiration (ʒʰ) is built from its plain form
    with ``sg`` set, as PanPhon's own ʃʰ differs from ʃ.
    """

    AFF = ("t", "d", "p")

    def __init__(self):
        import panphon
        import panphon.distance

        self.ft = panphon.FeatureTable()
        self.D = panphon.distance.Distance()
        self.sg = self.ft.names.index("sg")
        self.syl = self.ft.names.index("syl")
        self._c, self._v = {}, {}

    def _native(self, s):
        segs = self.ft.ipa_segs(s)
        if len(segs) != 1 or segs[0] != s:
            return None
        return self.ft.word_to_vector_list(s, numeric=True)[0]

    def spelled(self, s):
        s = unicodedata.normalize("NFD", s)
        if (
            len(s) >= 2
            and s[0] in self.AFF
            and unicodedata.category(s[1]).startswith("L")
            and unicodedata.category(s[1]) != "Lm"
        ):
            s = s[0] + "\u0361" + s[1:]
        return s

    def vec(self, s):
        if s not in self._v:
            sp = self.spelled(s)
            v = self._native(sp)
            if v is None and sp.endswith("ʰ"):
                v = self._native(sp[:-1])
                if v is not None:
                    v = list(v)
                    v[self.sg] = 1
            if v is None:
                raise SystemExit(f"PanPhon cannot read {s!r} as one segment")
            self._v[s] = v
        return self._v[s]

    def __call__(self, a, b):
        if (a, b) not in self._c:
            self._c[(a, b)] = self.D.weighted_substitution_cost(
                self.vec(a), self.vec(b)
            )
        return self._c[(a, b)]

    def is_vowel(self, s):
        return self.vec(s)[self.syl] == 1


def cluster_sums(rows, inv, dist, cells):
    """Returns ``{class: {cell: (n_groups, len(STATS))}}`` and n groups."""
    groups = sorted({r[0] for r in rows})
    gix = {g: i for i, g in enumerate(groups)}
    out = {
        k: {c: np.zeros((len(groups), len(STATS))) for c in cells}
        for k in ("all", "vowel", "consonant")
    }
    for group, lang, other, cell, subs in rows:
        inv_b = inv[(lang, other)]
        for g, rs in subs.items():
            nn = min(dist(g, t) for t in inv_b)
            kinds = ("all", "vowel" if dist.is_vowel(g) else "consonant")
            for s, n in rs.items():
                v = np.zeros(len(STATS))
                if s == DEL:
                    v[4] = n
                elif s in inv_b and s != g:
                    d = dist(g, s)
                    v[:4] = (n, d * n, nn * n, (d == nn) * n)
                else:
                    continue
                for k in kinds:
                    out[k][cell][gix[group]] += v
    return out, len(groups)


def summarize(b, t):
    dl = t[0] - b[0]
    return {
        "added_distance": (t[1] - b[1]) / dl if dl > 0 else np.nan,
        "nearest_distance": (t[2] - b[2]) / dl if dl > 0 else np.nan,
        "base_distance": b[1] / b[0] if b[0] > 0 else np.nan,
        "share_nearest": (t[3] - b[3]) / dl if dl > 0 else np.nan,
        "added_substitutions": dl,
        "added_deletions": t[4] - b[4],
    }


def model_block(rows, inv, dist, cells):
    cs, ng = cluster_sums(rows, inv, dist, cells)
    base, tog = cells
    draws = np.random.default_rng(list(SEED)).integers(0, ng, size=(BOOT, ng))
    blk = {"n_groups": ng}
    for k, c in cs.items():
        point = summarize(c[base].sum(0), c[tog].sum(0))
        boots = collections.defaultdict(list)
        for idx in draws:
            s = summarize(c[base][idx].sum(0), c[tog][idx].sum(0))
            if not np.isfinite(s["added_distance"]):
                continue
            for q, v in s.items():
                boots[q].append(v)
        blk[k] = {
            q: {
                "value": float(v),
                "ci": [
                    float(np.nanpercentile(boots[q], 2.5)),
                    float(np.nanpercentile(boots[q], 97.5)),
                ],
            }
            for q, v in point.items()
        }
    return blk


def main():
    dist = Dist()
    for name, read in (
        ("spliced", spliced_rows),
        ("switchlingua", switchlingua_rows),
    ):
        res = {"cells": list(CELLS[name]), "models": {}}
        for model in MODELS[name]:
            rows, spec = read(model)
            inv = {}
            for s in spec.values():
                a, b = s["inventory"]
                inv[(a, b)] = sorted(s["inventory"][b])
                inv[(b, a)] = sorted(s["inventory"][a])
            blk = model_block(rows, inv, dist, CELLS[name])
            res["models"][model] = blk
            a = blk["all"]
            print(
                f"{name} {model}: added {a['added_distance']['value']:.2f} "
                f"{a['added_distance']['ci']}, nearest "
                f"{a['nearest_distance']['value']:.2f}, share "
                f"{a['share_nearest']['value']:.2f}"
            )
        paths.write_json(
            paths.results("1_interference")
            / f"substitution_distance_{name}.json",
            res,
        )


if __name__ == "__main__":
    main()
