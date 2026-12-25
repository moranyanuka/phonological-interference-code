"""The language subspace: whitened centroid directions of 16 languages.

From frame-level hidden states with language labels::

  Sigma = mean within-language covariance + ridge * trace / D * I
  V     = right singular vectors of (C - m) Sigma^(-1/2), the first K-1
  A = Sigma^(1/2) V,  B = Sigma^(-1/2) V,  so B^T A = I

``C`` holds the 16 centroids and ``m`` their mean. At rank k,
``h - A_k B_k^T (h - c)`` sets the subspace coordinates of ``h`` to those of a
target ``c`` and leaves the other directions alone.
"""

import dataclasses
import json
import pathlib

import numpy as np

from phonint import paths

LANGS = [
    "English",
    "el_gr",
    "es",
    "fr",
    "german",
    "hi_in",
    "hu_hu",
    "italian",
    "ka_ge",
    "ko_kr",
    "pl_pl",
    "rw",
    "th",
    "tr",
    "vi_vn",
    "zu_za",
]
RIDGE_REL = 1e-3
RANK = 15
START = {"powsm": 6, "xeus": 14, "whisper": 21}
N_BLOCKS = {"powsm": 9, "xeus": 19, "whisper": 32}
DIM = {"powsm": 768, "xeus": 1024, "whisper": 1280}


@dataclasses.dataclass
class Basis:
    """One block's basis: ``A``, ``B`` (D, K-1), centroids ``C`` (K, D)."""

    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    m: np.ndarray
    S: np.ndarray
    classes: list
    meta: dict

    def rank(self, k):
        return self.A[:, :k], self.B[:, :k]

    def centroid(self, lang):
        return self.C[self.classes.index(lang)]


def fit_whitened(X, labels, classes=LANGS, ridge_rel=RIDGE_REL):
    """Fits the whitened basis (float64); also returns ``V`` and ``Sigma_w``."""
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels)
    d = X.shape[1]
    C = np.zeros((len(classes), d))
    Sw = np.zeros((d, d))
    for i, c in enumerate(classes):
        Z = X[labels == c].astype(np.float64)
        C[i] = Z.mean(0)
        Z -= C[i]
        Sw += (Z.T @ Z) / max(len(Z) - 1, 1)
    Sw /= len(classes)
    lam = float(ridge_rel * np.trace(Sw) / d)
    e, U = np.linalg.eigh(Sw + lam * np.eye(d))
    Wm, Wp = (U * e**-0.5) @ U.T, (U * e**0.5) @ U.T
    m = C.mean(0)
    _, S, Vt = np.linalg.svd((C - m) @ Wm, full_matrices=False)
    r = max(len(classes) - 1, 1)
    V = Vt[:r].T
    return {
        "classes": list(classes),
        "C": C,
        "m": m,
        "S": S[:r],
        "V": V,
        "A": Wp @ V,
        "B": Wm @ V,
        "Sigma_w": Sw,
        "ridge": lam,
    }


def fit_raw(X, labels, classes=LANGS):
    """Returns centroids and the SVD of the centred centroids (float32)."""
    X = np.asarray(X, dtype=np.float32)
    labels = np.asarray(labels)
    C = np.stack([X[labels == c].mean(0) for c in classes]).astype(np.float32)
    _, S, Vt = np.linalg.svd(C - C.mean(0), full_matrices=False)
    r = max(len(classes) - 1, 1)
    return C, S[:r].astype(np.float32), Vt[:r].astype(np.float32)


def random_basis(d, k, seed):
    """Returns a random orthonormal ``(d, k)`` basis."""
    q, _ = np.linalg.qr(
        np.random.default_rng(seed).standard_normal((d, k)).astype(np.float32)
    )
    return q


def basis_path(model, block, construction="whitened", root=None):
    root = pathlib.Path(root) if root else paths.data("release")
    return root / "bases" / model / f"{construction}_L{int(block)}.safetensors"


def save(path, fit, meta=None):
    """Writes tensors as safetensors and classes/scalars as a JSON sidecar."""
    from safetensors import numpy as stn

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("A", "B", "C", "m", "S", "V", "Sigma_w")
    stn.save_file(
        {
            k: np.ascontiguousarray(fit[k], dtype=np.float64)
            for k in keys
            if fit.get(k) is not None
        },
        str(path),
    )
    side = {"classes": list(fit["classes"]), **(meta or {})}
    path.with_suffix(".json").write_text(json.dumps(side, indent=1))


def load(model, block, construction="whitened", root=None):
    """Loads one block's `Basis`."""
    from safetensors import numpy as stn

    p = basis_path(model, block, construction, root)
    t = stn.load_file(str(p))
    side = json.loads(p.with_suffix(".json").read_text())
    return Basis(t["A"], t["B"], t["C"], t["m"], t["S"], side["classes"], side)


def edited_blocks(model, start=None):
    return range(START[model] if start is None else start, N_BLOCKS[model])


def load_blocks(model, k=RANK, start=None, construction="whitened", root=None):
    """Returns ``{block: (A_k, B_k)}`` for the edited blocks."""
    out = {}
    for b in edited_blocks(model, start):
        A, B = load(model, b, construction, root).rank(k)
        if np.abs(B.T @ A - np.eye(k)).max() > 1e-6:
            raise SystemExit(f"{model} block {b}: B^T A is not the identity.")
        out[b] = (A, B)
    return out


def random_blocks(model, k=RANK, seed=1, start=None):
    """Returns the random control: ``{block: (Q, Q)}``, seed ``seed*1000+b``."""
    return {
        b: (q, q)
        for b in edited_blocks(model, start)
        for q in [
            random_basis(DIM[model], k, seed * 1000 + b).astype(np.float64)
        ]
    }
