"""Tables the probe by layer (fig:probe) from 02_fit's arms.

Usage:
  python experiments/2_probe/03_layers.py --model powsm

Per layer: the main fit's held-out ``prob`` (mean probability on the true
language, averaged over languages; chance 1/16) with its speaker interval,
``acc``, the random-label control and ``selectivity``; and
``heldout_corpus``: every (language, corpus) test cell read by the
leave-one-corpus-out fit that never heard that corpus, averaged over cells,
clusters resampled within cells. ``saturation`` is the first layer within
0.01 of the best ``prob``; ``primary_layer`` maximizes ``selectivity``.

Writes ``experiments/2_probe/results/layers_<model>.json``.
"""

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import probe
from phonint.data import ipapack

SECTION = "2_probe"
TOL = 0.01
N_BOOT = 2000
CORPORA = ("commonvoice", "audiobook", "fleurs")


def boot_cells(cell, keys, vals, n=N_BOOT, seed=probe.SEED):
    """Mean over cells of each cell's mean, clusters resampled within cells."""
    g = np.random.default_rng(seed)
    cells = sorted(set(cell.tolist()))
    draws, point = np.zeros(n), []
    for c in cells:
        m = cell == c
        uniq, inv = np.unique(keys[m], return_inverse=True)
        sums = np.bincount(inv, weights=vals[m])
        cnts = np.bincount(inv).astype(float)
        point.append(sums.sum() / cnts.sum())
        idx = g.integers(0, len(uniq), size=(n, len(uniq)))
        draws += sums[idx].sum(1) / cnts[idx].sum(1)
    draws = np.sort(draws / len(cells))
    ci = [float(draws[int(0.025 * n)]), float(draws[int(0.975 * n)])]
    return float(np.mean(point)), ci


def saturation(rows, key="prob", tol=TOL):
    vals = [(r["layer"], r[key]) for r in rows]
    best_layer, best = max(vals, key=lambda t: t[1])
    layer = next(k for k, v in vals if v >= best - tol)
    return {"tol": tol, "layer": layer, "max_layer": best_layer, "max": best}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=ipapack.MODELS)
    a = ap.parse_args()

    root = paths.work(SECTION, f"fit_{a.model}")
    main_s = paths.read_json(root / "main.json")
    loco = {
        c: (
            paths.read_json(root / f"loco_{c}.json"),
            np.load(root / f"loco_{c}_frames.npz"),
        )
        for c in CORPORA
    }
    layers = [r["layer"] for r in main_s["layers"]]
    for c, (s, _) in loco.items():
        if [r["layer"] for r in s["layers"]] != layers:
            raise SystemExit(f"loco_{c} covers other layers than main.")

    rows = []
    for i, k in enumerate(layers):
        r = main_s["layers"][i]
        t = r["test"]
        row = {
            "layer": k,
            "prob": t["prob"],
            "prob_ci_spk": t["prob_ci_spk"],
            "acc": t["acc"],
            "acc_ci_spk": t["acc_ci_spk"],
            "prob_random_label": r["prob_random_label"],
            "acc_random_label": r["acc_random_label"],
            "acc_uninformative": r["acc_uninformative"],
            "selectivity": r["selectivity"],
            "loco": {},
        }
        cells, keys, pv, av, chance = [], [], [], [], {}
        for c, (s, fr) in loco.items():
            h = s["layers"][i]["test"]
            row["loco"][c] = {
                "prob": h["prob"],
                "prob_ci_spk": h["prob_ci_spk"],
                "acc": h["acc"],
                "chance": s["chance"],
                "n_classes": len(s["classes"]),
            }
            cells.append(np.array([f"{x}|{c}" for x in fr["lang"]]))
            keys.append(fr["keys"])
            pv.append(fr["ptrue"][i])
            av.append(fr["correct"][i])
            for x in set(fr["lang"].tolist()):
                chance[f"{x}|{c}"] = s["chance"]
        cells, keys = np.concatenate(cells), np.concatenate(keys)
        pp, pci = boot_cells(cells, keys, np.concatenate(pv))
        aa, aci = boot_cells(cells, keys, np.concatenate(av))
        row["heldout_corpus"] = {
            "prob": pp,
            "prob_ci_spk": pci,
            "acc": aa,
            "acc_ci_spk": aci,
            "n_cells": len(chance),
            "chance": float(np.mean(list(chance.values()))),
        }
        rows.append(row)

    primary = max(rows, key=lambda r: r["selectivity"])["layer"]
    if primary != probe.PRIMARY[a.model]:
        raise SystemExit(
            f"Selected L{primary}, phonint.probe.PRIMARY has "
            f"L{probe.PRIMARY[a.model]}."
        )
    counts = {
        k: main_s[k]
        for k in (
            "n_train_frames",
            "n_test_frames",
            "n_train_utts",
            "n_test_utts",
            "n_train_speakers",
            "n_test_speakers",
        )
    }
    out = {
        "model": a.model,
        "classes": main_s["classes"],
        "chance": main_s["chance"],
        "primary_layer": primary,
        "saturation": saturation(rows),
        "counts": counts,
        "per_layer": rows,
    }
    dst = paths.results(SECTION) / f"layers_{a.model}.json"
    paths.write_json(dst, out)
    for r in rows:
        print(
            f"  L{r['layer']:<3d} prob {r['prob']:.3f}  held-out corpus "
            f"{r['heldout_corpus']['prob']:.3f}  shuffled "
            f"{r['prob_random_label']:.3f}"
        )
    print(f"  saturation L{out['saturation']['layer']}, primary L{primary}")
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
