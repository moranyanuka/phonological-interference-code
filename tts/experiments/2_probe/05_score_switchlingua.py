"""Scores the TTS probe's SEP/TOG drop on SwitchLingua (fig:probedelta).

Usage:
  python tts/experiments/2_probe/05_score_switchlingua.py

Unit: one language span of one sentence (576). Its value in a cell is the
block 7 probe's mean probability on the span's own language over the emit
rows inside the span (chance 1/16), averaged over the four seeds. SEP is the
span generated alone; TOG is the whole sentence in one generation, split at
the aligner's cut. ``delta`` is the per-span SEP - TOG. Intervals are cluster
bootstraps over sentences (``ci_item``) and SwitchLingua conversations
(``ci_conversation``), 4,000 draws.

Writes ``results/switchlingua_cv3.json``.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tpaths
from phonint_tts import readout

from phonint import paths
from phonint import stats
from phonint.data import ipapack

SET = "switchlingua"
N_BOOT = 4000


def main():
    its = readout.switch.items()
    toks = readout.read_tokens(SET)
    cut_of = readout.cuts(SET)
    ci = {c: i for i, c in enumerate(ipapack.LANGS)}
    values, excluded, empty = [], 0, 0
    for key in sorted(its):
        langs = [readout.CLASS[lg] for _, _, lg in its[key]["spans"]]
        if len(langs) != 2:
            raise SystemExit(f"{key}: {len(langs)} spans")
        for s in readout.SEEDS:
            name = readout.sl_name(key, "tog", None, s)
            n_tok = len(toks[name]["tokens"])
            cut = cut_of[name]
            if cut is None:
                excluded += 1
            else:
                P = readout.load_read(SET, name, toks[name]["tokens"])
                t = readout.emit_times(n_tok)
                for side, (lo, hi) in enumerate(
                    ((0.0, cut), (cut, n_tok / readout.TOK_HZ))
                ):
                    v = readout.own_prob(P, t, lo, hi, ci[langs[side]])
                    empty += v is None
                    values.append((f"{key}:{'AB'[side]}", "tog", v))
            for side in (0, 1):
                name = readout.sl_name(key, "sep", side, s)
                tk = toks[name]["tokens"]
                P = readout.load_read(SET, name, tk)
                t = readout.emit_times(len(tk))
                v = readout.own_prob(
                    P, t, 0.0, len(tk) / readout.TOK_HZ, ci[langs[side]]
                )
                empty += v is None
                values.append((f"{key}:{'AB'[side]}", "sep", v))
    H = readout.per_half(values, ("sep", "tog"))
    hs = sorted(H)
    rec = [h.split(":")[0] for h in hs]
    conv = [readout.conversation(k) for k in rec]

    def ci_of(vals):
        pt, lo, hi = stats.boot_ci_fast(rec, vals, n=N_BOOT)
        _, clo, chi = stats.boot_ci_fast(conv, vals, n=N_BOOT)
        return {"value": pt, "ci_item": [lo, hi], "ci_conversation": [clo, chi]}

    out = {
        "model": readout.MODEL,
        "layer": readout.LAYER,
        "n_spans": len(hs),
        "n_recordings": len(set(rec)),
        "n_conversations": len(set(conv)),
        "n_tog_without_cut": excluded,
        "n_reads_without_rows": empty,
        "p_own_sep": ci_of([H[h]["sep"] for h in hs]),
        "p_own_tog": ci_of([H[h]["tog"] for h in hs]),
        "delta": ci_of([H[h]["sep"] - H[h]["tog"] for h in hs]),
    }
    p = paths.write_json(
        tpaths.results(readout.SECTION) / f"{SET}_cv3.json", out
    )
    print(
        f"cv3: {len(hs)} spans, SEP {out['p_own_sep']['value']:.3f}, TOG "
        f"{out['p_own_tog']['value']:.3f}, delta "
        f"{out['delta']['value']:+.3f} -> {p}"
    )


if __name__ == "__main__":
    main()
