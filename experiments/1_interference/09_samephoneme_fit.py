"""Does the same phoneme lose more next to a language that lacks it?

Usage:
  python experiments/1_interference/09_samephoneme_fit.py

Reads `08_samephoneme_positions.py`'s rows (``rare`` positions excluded) and
fits one logistic regression per model and set on the exact-match outcome of
every reference position before (c = 0) and after (c = 1):

  logit P(hit) = a(p,A) + b(A,B) + d·u − c·[α(p,A) + β(A,B) + γ·u]

with u = 1 when B lacks p. Each phoneme of a language and each ordered pair
gets its own baseline and drop; γ is the extra fall in log-odds when the
partner lacks the phoneme (0 if the drop depends only on the phoneme), and
e^γ the extra factor on the odds. γ is identified only by the phonemes that
are unshared next to some partners and shared next to others
(``n_flipping_types``). Maximum likelihood on the counts per cell and
condition, L-BFGS with a ridge of 1/C = 1e-4 (γ at C = 1e2 and 1e6 in
``ridge_check``); a TTS position enters with its hit averaged over seeds.
Percentile interval over clips (Spliced FLEURS, 1,000 draws), speaker groups
(recognizer steering) or utterances (TTS steering), 400 draws, refit on each.

Writes ``results/samephoneme.json``: ``sets.<spliced|steer>.<model>`` with
``gamma`` (value, ci), ``odds_ratio`` (value, ci), ``ridge_check``,
``n_positions``, ``n_clusters``, ``n_flipping_types``.
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import pathlib
import sys
import warnings

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np
from scipy import sparse

from phonint import paths

SECTION = "interference"
BOOT_SEED = 20260920
DRAWS = {"spliced": 1000, "steer": 400}
COND = {"spliced": ("same", "tog"), "steer": ("base", "edit")}
MODELS = {
    "spliced": ("powsm", "powsm_att", "xeus", "tts"),
    "steer": ("powsm", "xeus", "tts"),
}
C_MAIN, C_CHECK = 1e4, (1e2, 1e6)
_G = {}


class Design:
    """Cells (A, p, B, u) by clusters, so a resample is a matrix product."""

    def __init__(self, rows, kind):
        c0, c1 = COND[kind]
        unit = "unit" if kind == "spliced" else "group"
        self.clusters = sorted({r[unit] for r in rows})
        cix = {k: i for i, k in enumerate(self.clusters)}
        self.keys = sorted({self.key(r) for r in rows})
        kix = {k: i for i, k in enumerate(self.keys)}
        shape = (len(self.clusters), len(self.keys))
        self.N, self.H0, self.H1 = (np.zeros(shape) for _ in range(3))
        for r in rows:
            i, j = cix[r[unit]], kix[self.key(r)]
            if "n" in r:
                h0, h1 = r["hit"][c0] / r["n"][c0], r["hit"][c1] / r["n"][c1]
            else:
                h0, h1 = r["hit"][c0], r["hit"][c1]
            self.N[i, j] += 1
            self.H0[i, j] += h0
            self.H1[i, j] += h1
        self.x = np.array([k[3] for k in self.keys], dtype=float)
        types = sorted({k[:2] for k in self.keys})
        pairs = sorted({(k[0], k[2]) for k in self.keys})
        tix = {t: i for i, t in enumerate(types)}
        pix = {p: i for i, p in enumerate(pairs)}
        d = np.zeros((len(self.keys), len(types) + len(pairs)))
        for j, k in enumerate(self.keys):
            d[j, tix[k[:2]]] = 1
            d[j, len(types) + pix[(k[0], k[2])]] = 1
        self.D = d
        status = {}
        for k in self.keys:
            status.setdefault(k[:2], set()).add(k[3])
        self.n_flipping = sum(1 for v in status.values() if v == {0, 1})

    @staticmethod
    def key(r):
        return (r["A"], r["p"], r["B"], int(r["tier"] == "unshared"))


def design_matrix(d):
    """Rows: cells x (before, after) x (hit, miss)."""
    k = len(d.keys)
    base = sparse.hstack(
        [sparse.csr_matrix(d.D), sparse.csr_matrix(d.x[:, None])]
    ).tocsr()
    zero = sparse.csr_matrix(base.shape)
    before = sparse.hstack([base, zero])
    after = sparse.hstack([base, -base])
    x = sparse.vstack([before, before, after, after]).tocsr()
    y = np.concatenate([np.ones(k), np.zeros(k), np.ones(k), np.zeros(k)])
    return x, y


def weights(d, cw):
    n, h0, h1 = cw @ d.N, cw @ d.H0, cw @ d.H1
    return np.concatenate([h0, n - h0, h1, n - h1]).clip(min=0.0)


def fit(x, y, w, c=C_MAIN, init=None):
    """Returns ``(γ, (coef, intercept))``."""
    from sklearn import linear_model

    m = linear_model.LogisticRegression(
        C=c,
        fit_intercept=True,
        solver="lbfgs",
        max_iter=5000,
        tol=1e-8,
        warm_start=init is not None,
    )
    if init is not None:
        m.coef_, m.intercept_ = init[0].copy(), init[1].copy()
        m.classes_ = np.array([0.0, 1.0])
    keep = w > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(x[keep], y[keep], sample_weight=w[keep])
    return float(m.coef_[0, -1]), (m.coef_, m.intercept_)


def _draws(seeds):
    d, x, y, init = _G["d"], _G["x"], _G["y"], _G["init"]
    k = len(d.clusters)
    out = []
    for s in seeds:
        rng = np.random.default_rng([BOOT_SEED, s])
        cw = rng.multinomial(k, np.full(k, 1 / k)).astype(float)
        out.append(fit(x, y, weights(d, cw), init=init)[0])
    return out


def interval(xs):
    x = np.sort(np.asarray(xs))
    return [
        float(x[int(0.025 * len(x))]),
        float(x[min(len(x) - 1, int(0.975 * len(x)))]),
    ]


def run(rows, kind, draws, workers):
    d = Design(rows, kind)
    x, y = design_matrix(d)
    one = np.ones(len(d.clusters))
    g, init = fit(x, y, weights(d, one))
    check = {f"C={c:g}": fit(x, y, weights(d, one), c=c)[0] for c in C_CHECK}
    _G.update(d=d, x=x, y=y, init=init)
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=ctx) as ex:
        parts = ex.map(
            _draws, [list(range(i, draws, workers)) for i in range(workers)]
        )
        dr = [v for part in parts for v in part]
    ci = interval(dr)
    return {
        "gamma": {"value": g, "ci": ci, "n_draws": len(dr)},
        "odds_ratio": {
            "value": float(np.exp(g)),
            "ci": [float(np.exp(v)) for v in ci],
        },
        "ridge_check": check,
        "n_positions": int(d.N.sum()),
        "n_clusters": len(d.clusters),
        "n_flipping_types": d.n_flipping,
    }


def load(kind, model):
    c0, c1 = COND[kind]
    p = paths.work(SECTION, "samephoneme", f"{kind}_{model}.jsonl", make=False)
    return [
        r
        for r in paths.read_jsonl(p)
        if r["tier"] != "rare"
        and ("n" not in r or (r["n"][c0] > 0 and r["n"][c1] > 0))
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    out = {"model": "logit P(hit) = a + b + d·u − c·(α + β + γ·u)", "sets": {}}
    for kind, models in MODELS.items():
        out["sets"][kind] = {}
        for m in models:
            p = paths.work(
                SECTION, "samephoneme", f"{kind}_{m}.jsonl", make=False
            )
            if not p.exists():
                print(f"{kind} {m}: no positions (run 08); skipped")
                continue
            o = run(load(kind, m), kind, DRAWS[kind], a.workers)
            out["sets"][kind][m] = o
            g, r = o["gamma"], o["odds_ratio"]
            print(
                f"{kind} {m}: γ = {g['value']:.2f} "
                f"[{g['ci'][0]:.2f}, {g['ci'][1]:.2f}], "
                f"e^γ = {r['value']:.1f} [{r['ci'][0]:.2f}, {r['ci'][1]:.1f}], "
                f"{o['n_flipping_types']} flipping phonemes",
                flush=True,
            )
    p = paths.write_json(
        paths.results("1_interference") / "samephoneme.json", out
    )
    print(f"-> {p}")


if __name__ == "__main__":
    main()
