"""Cluster-bootstrap intervals, each seeded from its own cluster keys.

A cell's interval depends only on its own members, so it reproduces exactly
whatever else a run computes. Intervals are percentile intervals at indices
``int(0.025 n)`` and ``int(0.975 n)`` of the sorted draws.
"""

import collections
import concurrent.futures
import hashlib
import multiprocessing
import random

BOOT = 10000
SEED = 20260726


def seqsum(xs):
    """Adds left to right, as ``sum`` did before Python 3.12.

    Python 3.12's ``sum`` compensates float rounding, which moves results in
    the last digit; this keeps them identical on every Python version.
    """
    total = 0
    for x in xs:
        total += x
    return total


def _rng(*key_sets):
    h = hashlib.blake2b(digest_size=8)
    h.update(str(SEED).encode())
    for ks in key_sets:
        h.update(b"\x00" + "\x01".join(sorted(str(k) for k in ks)).encode())
    return random.Random(int.from_bytes(h.digest(), "big"))


def _groups(pairs):
    g = collections.defaultdict(list)
    for k, v in pairs:
        g[k].append(v)
    return g


def _mean_of(groups, keys):
    num = den = 0
    for k in keys:
        num += seqsum(groups[k])
        den += len(groups[k])
    return num / den if den else float("nan")


def boot_ci(pairs, n=BOOT):
    """Mean of ``[(cluster, value)]`` with a cluster-bootstrap interval.

    Returns:
      ``(mean, lo, hi)``.
    """
    g = _groups(pairs)
    keys = list(g)
    if not keys:
        return (float("nan"),) * 3
    rng = _rng(keys)
    draws = sorted(
        _mean_of(g, [keys[rng.randrange(len(keys))] for _ in keys])
        for _ in range(n)
    )
    return _mean_of(g, keys), draws[int(0.025 * n)], draws[int(0.975 * n)]


def boot_ratio(triples, n=BOOT):
    """Ratio of means of ``[(cluster, num, den)]`` with a bootstrap interval.

    Returns:
      ``(sum num / sum den, lo, hi)``; draws with a zero denominator are
      dropped.
    """
    g = collections.defaultdict(list)
    for k, num, den in triples:
        g[k].append((num, den))
    keys = list(g)
    if not keys:
        return (float("nan"),) * 3

    def ratio(ks):
        sn = sd = 0.0
        for k in ks:
            for num, den in g[k]:
                sn += num
                sd += den
        return sn / sd if sd else float("nan")

    rng = _rng(keys)
    draws = [
        ratio([keys[rng.randrange(len(keys))] for _ in keys]) for _ in range(n)
    ]
    draws = sorted(d for d in draws if d == d)
    m = len(draws)
    if not m:
        return ratio(keys), float("nan"), float("nan")
    hi = draws[min(m - 1, int(0.975 * m))]
    return ratio(keys), draws[int(0.025 * m)], hi


class Job:
    """A pending bootstrap, run by `resolve`."""

    __slots__ = ("data", "n", "kind")

    def __init__(self, data, n, kind):
        self.data, self.n, self.kind = list(data), n, kind

    def run(self):
        if not self.data:
            return {"value": None, "ci": [None, None], "n": 0}
        f = boot_ci if self.kind == "mean" else boot_ratio
        p, lo, hi = f(self.data, self.n)
        return {
            "value": p,
            "ci": [lo, hi],
            "n": len({t[0] for t in self.data}),
        }


def boot(pairs, n=BOOT):
    """Returns a `Job` for `boot_ci`, resolving to ``{value, ci, n}``."""
    return Job(pairs, n, "mean")


def boot_rel(triples, n=BOOT):
    """Returns a `Job` for `boot_ratio`."""
    return Job(triples, n, "ratio")


def _run(job):
    return job.run()


def _walk(x, fn):
    if isinstance(x, Job):
        return fn(x)
    if isinstance(x, dict):
        return {k: _walk(v, fn) for k, v in x.items()}
    if isinstance(x, list):
        return [_walk(v, fn) for v in x]
    return x


def resolve(tree, workers=1):
    """Runs every `Job` in a tree of dicts and lists and substitutes results."""
    jobs = []
    _walk(tree, jobs.append)
    if workers > 1 and len(jobs) > 1:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=multiprocessing.get_context("fork"),
        ) as ex:
            res = list(ex.map(_run, jobs, chunksize=1))
    else:
        res = [j.run() for j in jobs]
    table = {id(j): r for j, r in zip(jobs, res, strict=True)}
    return _walk(tree, lambda j: table[id(j)])


def mean(xs):
    """Mean of the non-None values, or None."""
    xs = [x for x in xs if x is not None]
    return seqsum(xs) / len(xs) if xs else None


def boot_ci_fast(keys, vals, n=4000):
    """`boot_ci` for many clusters, with the draws vectorized in numpy.

    Each draw resamples clusters with replacement and weights each by its
    number of values.

    Returns:
      ``(mean, lo, hi)``.
    """
    import numpy as np

    keys = np.asarray(keys)
    vals = np.asarray(vals, dtype=float)
    uniq, inv = np.unique(keys, return_inverse=True)
    k = len(uniq)
    sums = np.bincount(inv, weights=vals, minlength=k)
    cnts = np.bincount(inv, minlength=k).astype(float)
    point = sums.sum() / cnts.sum()
    g = np.random.default_rng(_rng(uniq.tolist()).randrange(2**63))
    draws = np.empty(n)
    step = max(1, int(4e6 // max(k, 1)))
    for i in range(0, n, step):
        j = min(n, i + step)
        idx = g.integers(0, k, size=(j - i, k))
        draws[i:j] = sums[idx].sum(1) / cnts[idx].sum(1)
    draws.sort()
    lo, hi = draws[int(0.025 * n)], draws[int(0.975 * n)]
    return float(point), float(lo), float(hi)


def boot_voice(rows, n=4000, seed=20260911):
    """Mean of values that each depend on several voices, with an interval.

    ``rows`` is ``[(voices, value)]``. Each draw gives every voice (in sorted
    order) a multinomial count and each row the product of its distinct
    voices' counts; the statistic is the weighted mean.

    Returns:
      ``(mean, lo, hi)``.
    """
    import numpy as np

    if not rows:
        return (float("nan"),) * 3
    voices = sorted({v for vs, _ in rows for v in vs})
    ix = {v: i for i, v in enumerate(voices)}
    members = [sorted({ix[v] for v in vs}) for vs, _ in rows]
    val = np.array([r[1] for r in rows], dtype=float)
    rng = np.random.default_rng(seed)
    k = len(voices)
    W = rng.multinomial(k, np.full(k, 1.0 / k), size=n).astype(float)
    W = np.hstack([W, np.ones((n, 1))])
    M = np.full((len(members), max(len(m) for m in members)), k)
    for i, m in enumerate(members):
        M[i, : len(m)] = m
    wt = W[:, M].prod(axis=2)
    tot = wt.sum(axis=1)
    ok = tot > 0
    draws = np.sort((wt[ok] * val).sum(axis=1) / tot[ok])
    m = len(draws)
    hi = draws[min(m - 1, int(0.975 * m))]
    return float(val.mean()), float(draws[int(0.025 * m)]), float(hi)
