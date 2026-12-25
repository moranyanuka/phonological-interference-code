"""Unit tests for the whitened basis, the edit hook and frame languages."""

import numpy as np
import pytest

from phonint import subspace
from phonint import wle


def _toy(seed=0, k=4, d=12, n=200):
    rng = np.random.default_rng(seed)
    classes = [f"l{i}" for i in range(k)]
    means = rng.normal(size=(k, d)) * 3
    X = np.concatenate([means[i] + rng.normal(size=(n, d)) for i in range(k)])
    y = np.repeat(classes, n)
    return X, y, classes


def test_whitened_basis_is_biorthogonal():
    X, y, classes = _toy()
    fit = subspace.fit_whitened(X, y, classes)
    A, B = fit["A"], fit["B"]
    np.testing.assert_allclose(B.T @ A, np.eye(A.shape[1]), atol=1e-8)
    S = fit["Sigma_w"] + fit["ridge"] * np.eye(X.shape[1])
    np.testing.assert_allclose(A, S @ B, atol=1e-8)


def test_setting_coordinates_moves_only_the_subspace():
    X, y, classes = _toy()
    fit = subspace.fit_whitened(X, y, classes)
    A, B = fit["A"], fit["B"]
    h, c = X[:5], fit["C"][2]
    edited = h - ((h - c) @ B) @ A.T
    np.testing.assert_allclose(edited @ B, np.tile(c @ B, (5, 1)), atol=1e-8)


def test_edit_hook_is_identity_until_armed():
    torch = pytest.importorskip("torch")
    from phonint import edit

    lin = torch.nn.Linear(6, 6)
    x = torch.randn(1, 5, 6)
    e = edit.Edit(lin)
    with torch.no_grad():
        plain = lin(x).clone()
        e.arm_shift(np.ones(6, dtype=np.float32))
        shifted = lin(x).clone()
    e.close()
    assert torch.allclose(shifted, plain + 1)
    assert e.n_fired == 1


def test_frame_languages_split_at_gap_midpoints():
    runs = [(0.0, 1.0, "fr"), (1.2, 2.0, "en")]
    langs = wle.frame_languages(runs, 10, 0.2)
    assert langs[:5] == ["fr"] * 5
    assert langs[6:] == ["en"] * 4
