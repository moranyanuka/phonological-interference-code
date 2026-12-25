"""Scores the TTS probe's SEP/TOG drop on Spliced FLEURS and joins it to recall.

Usage:
  python tts/experiments/2_probe/06_score_spliced.py

Unit: one scored half (600). Its value in a cell is the block 7 probe's mean
probability on the half's own language over the emit rows inside the half
(chance 1/16), averaged over the four seeds. SEP is the half generated beside
another sentence of its own language, TOG beside the other language, ALONE the
half by itself; a two-half generation is split at the aligner's cut.
``delta`` is the per-half SEP - TOG. Intervals resample clips (``ci_clip``),
4,000 draws.

``join`` relates each half's probe drop, p_own(SEP) - p_own(TOG), to the same
half's drop in unshared phoneme recall, r(SEP) - r(TOG) (lenient, seeds
averaged, from ``1_interference/results/spliced_tts.json``): Spearman rho over
halves, pooled and within ordered pair x position (ranks taken and centred
within each of the 60 strata, scaled by stratum size), with a clip bootstrap
(2,000 draws); and the recall drop by tercile of the probe drop.

Writes ``results/spliced_cv3.json``.
"""

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tpaths
from phonint_tts import readout

from phonint import paths
from phonint import stats
from phonint.data import ipapack
from phonint.data import spliced_fleurs

SET = "spliced"
N_BOOT = 4000
N_BOOT_RHO = 2000
SEED_RHO = 20260912
CELLS = ("alone", "same", "tog")


def avg_ranks(v):
    """Ranks 1..n, ties given their average rank."""
    v = np.asarray(v, dtype=float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    sv = v[order]
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def strat_rho(x, y, groups):
    """Spearman rho on ranks centred and scaled within each group."""
    x, y, groups = (
        np.asarray(x, float),
        np.asarray(y, float),
        np.asarray(groups),
    )
    ux, uy = np.zeros(len(x)), np.zeros(len(y))
    for g in np.unique(groups):
        m = groups == g
        n = int(m.sum())
        if n < 2:
            continue
        ux[m] = (avg_ranks(x[m]) - (n + 1) / 2.0) / n
        uy[m] = (avg_ranks(y[m]) - (n + 1) / 2.0) / n
    den = np.sqrt((ux**2).sum() * (uy**2).sum())
    return float((ux * uy).sum() / den) if den > 0 else float("nan")


def rho_ci(x, y, groups, clips):
    """Returns ``(rho, lo, hi)``; both halves of a clip are drawn together."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    groups, clips = np.asarray(groups), np.asarray(clips)
    pt = strat_rho(x, y, groups)
    uniq = np.unique(clips)
    idx_of = {c: np.flatnonzero(clips == c) for c in uniq}
    rng = np.random.default_rng(SEED_RHO)
    draws = []
    for _ in range(N_BOOT_RHO):
        take = np.concatenate(
            [idx_of[c] for c in rng.choice(uniq, size=len(uniq))]
        )
        d = strat_rho(x[take], y[take], groups[take])
        if np.isfinite(d):
            draws.append(d)
    draws = np.sort(draws)
    m = len(draws)
    return (
        pt,
        float(draws[int(0.025 * m)]),
        float(draws[min(m - 1, int(0.975 * m))]),
    )


def ci_clip(clips, vals):
    pt, lo, hi = stats.boot_ci_fast(clips, vals, n=N_BOOT)
    return {"value": pt, "ci_clip": [lo, hi]}


def join(H, cs):
    pc = paths.read_json(tpaths.results("1_interference") / "spliced_tts.json")[
        "per_clip"
    ]
    xs, ys, gs, clips = [], [], [], []
    for h in sorted(H):
        uid, side = h.split(":")
        rec = pc.get(uid)
        if rec is None:
            continue
        ra, rb = rec["same"]["recall"][side], rec["tog"]["recall"][side]
        if ra is None or rb is None:
            continue
        xs.append(H[h]["same"] - H[h]["tog"])
        ys.append(ra - rb)
        gs.append(f"{cs[uid]['lang_a']}|{cs[uid]['lang_b']}/{side}")
        clips.append(uid)
    xs, ys, clips = np.asarray(xs), np.asarray(ys), np.asarray(clips)
    rp, rlo, rhi = rho_ci(xs, ys, np.zeros(len(xs)), clips)
    sp, slo, shi = rho_ci(xs, ys, gs, clips)
    terc = []
    for name, ix in zip(
        ("low", "mid", "high"),
        np.array_split(np.argsort(xs, kind="stable"), 3),
        strict=True,
    ):
        terc.append(
            {
                "tercile": name,
                "n_halves": int(len(ix)),
                "probe_range": [float(xs[ix].min()), float(xs[ix].max())],
                "probe_mean": float(xs[ix].mean()),
                "recall_drop": ci_clip(clips[ix], ys[ix]),
            }
        )
    return {
        "n_halves": int(len(xs)),
        "n_clips": int(len(set(clips.tolist()))),
        "rho_pooled": {"value": rp, "ci_clip": [rlo, rhi]},
        "rho_within_pair_position": {
            "value": sp,
            "ci_clip": [slo, shi],
            "n_strata": int(len(set(gs))),
        },
        "by_probe_tercile": terc,
    }


def main():
    cs = spliced_fleurs.clips()
    toks = readout.read_tokens(SET)
    cut_of = readout.cuts(SET)
    ci = {c: i for i, c in enumerate(ipapack.LANGS)}
    values, excluded, empty = [], 0, 0
    for uid in sorted(cs):
        c = cs[uid]
        H = c["halves"]
        srcs = {
            "a": {
                "alone": (readout.sep_job(H["a"]), None),
                "tog": (readout.two_job(H["a"], H["b"]), 0),
                "same": (readout.two_job(H["a"], H["pa"]), 0),
            },
            "b": {
                "alone": (readout.sep_job(H["b"]), None),
                "tog": (readout.two_job(H["a"], H["b"]), 1),
                "same": (readout.two_job(H["pb"], H["b"]), 1),
            },
        }
        for side in spliced_fleurs.SIDES:
            own = ci[readout.CLASS[c["lang_a" if side == "a" else "lang_b"]]]
            for cell in CELLS:
                job, idx = srcs[side][cell]
                for s in readout.SEEDS:
                    name = f"{job}_s{s}"
                    tk = toks[name]["tokens"]
                    end = len(tk) / readout.TOK_HZ
                    if idx is None:
                        lo, hi = 0.0, end
                    else:
                        cut = cut_of[name]
                        if cut is None:
                            excluded += 1
                            continue
                        lo, hi = (0.0, cut) if idx == 0 else (cut, end)
                    P = readout.load_read(SET, name, tk)
                    v = readout.own_prob(
                        P, readout.emit_times(len(tk)), lo, hi, own
                    )
                    empty += v is None
                    values.append((f"{uid}:{side}", cell, v))
    H = readout.per_half(values, CELLS)
    hs = sorted(H)
    clips = [h.split(":")[0] for h in hs]
    out = {
        "model": readout.MODEL,
        "layer": readout.LAYER,
        "n_halves": len(hs),
        "n_clips": len(set(clips)),
        "n_cuts_missing": excluded,
        "n_reads_without_rows": empty,
        "p_own_alone": ci_clip(clips, [H[h]["alone"] for h in hs]),
        "p_own_sep": ci_clip(clips, [H[h]["same"] for h in hs]),
        "p_own_tog": ci_clip(clips, [H[h]["tog"] for h in hs]),
        "delta": ci_clip(clips, [H[h]["same"] - H[h]["tog"] for h in hs]),
        "join": join(H, cs),
    }
    p = paths.write_json(
        tpaths.results(readout.SECTION) / f"{SET}_cv3.json", out
    )
    j = out["join"]
    print(
        f"cv3: {len(hs)} halves, SEP {out['p_own_sep']['value']:.3f}, TOG "
        f"{out['p_own_tog']['value']:.3f}, delta "
        f"{out['delta']['value']:+.3f}; rho "
        f"{j['rho_pooled']['value']:.3f}, within pair x position "
        f"{j['rho_within_pair_position']['value']:.3f} -> {p}"
    )


if __name__ == "__main__":
    main()
