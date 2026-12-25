"""The language probe: a 16-way logistic regression on one layer's frames.

Frames are standardized with the training frames' mean and standard
deviation; the readout is multinomial logistic regression (C=1, 500 lbfgs
iterations, seeded). Probes are stored as
``$PI_DATA/release/probes/<model>/<arm>/L<layer>.safetensors`` with a JSON
sidecar.
"""

import json

import numpy as np

from phonint import paths

SEED = 20260801
C = 1.0
MAX_ITER = 500
PRIMARY = {"powsm": 8, "xeus": 17, "whisper": 22}


class Probe:
    """Standardize, then a linear softmax readout over ``classes``."""

    def __init__(self, W, b, mean, scale, classes, layer):
        self.W = np.ascontiguousarray(W, dtype=np.float32)
        self.b = np.ascontiguousarray(b, dtype=np.float32)
        self.mean = np.ascontiguousarray(mean, dtype=np.float32)
        self.scale = np.ascontiguousarray(scale, dtype=np.float32)
        self.classes = list(classes)
        self.layer = int(layer)

    def logits(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean) / self.scale
        return Z @ self.W.T + self.b

    def proba(self, X):
        z = self.logits(X)
        z = z - z.max(axis=-1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=-1, keepdims=True)


def standardize(X):
    """Returns ``(Z, mean, sd)`` for training frames ``X``."""
    mu = X.mean(0)
    sd = X.std(0) + 1e-6
    return (X - mu) / sd, mu, sd


def fit(Z, y, c=C, max_iter=MAX_ITER, seed=SEED):
    """Fits the readout on standardized frames; returns the sklearn model."""
    from sklearn import linear_model

    m = linear_model.LogisticRegression(
        C=c, max_iter=max_iter, random_state=seed
    )
    m.fit(Z, y)
    return m


def from_sklearn(m, mu, sd, layer):
    return Probe(m.coef_, m.intercept_, mu, sd, m.classes_, layer)


def path(model, layer, arm="main"):
    return paths.data(
        "release", "probes", model, arm, f"L{int(layer)}.safetensors"
    )


def save(probe, model, arm="main", **meta):
    from safetensors import numpy as stn

    p = path(model, probe.layer, arm)
    p.parent.mkdir(parents=True, exist_ok=True)
    stn.save_file(
        {"W": probe.W, "b": probe.b, "mean": probe.mean, "scale": probe.scale},
        str(p),
    )
    side = {
        "model": model,
        "arm": arm,
        "layer": probe.layer,
        "classes": probe.classes,
        **meta,
    }
    paths.write_json(p.with_suffix(".json"), side)
    return p


def load(model, layer, arm="main"):
    from safetensors import numpy as stn

    p = path(model, layer, arm)
    t = stn.load_file(str(p))
    side = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    return Probe(t["W"], t["b"], t["mean"], t["scale"], side["classes"], layer)


def load_all(model, arm="main"):
    """Returns ``{layer: Probe}`` for every stored layer."""
    d = paths.data("release", "probes", model, arm)
    layers = sorted(int(p.stem[1:]) for p in d.glob("L*.safetensors"))
    if not layers:
        raise SystemExit(f"No probes under {d}; run experiments/2_probe.")
    return {k: load(model, k, arm) for k in layers}
