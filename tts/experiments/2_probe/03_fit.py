"""Fits the language probe on the TTS's speech-token rows, by layer.

Usage:
  python tts/experiments/2_probe/03_fit.py [--workers 16]

Runs the recognizers' probe fit (``experiments/2_probe/02_fit.py``) and its
by-layer table (``03_layers.py``) unchanged on ``acts_cv3.pt`` from
``02_acts.py``: the same arms, classes, regularization, bootstrap and
selection rule, with block 7 as the primary layer.

Writes the probes to ``$PI_DATA/release/probes/cv3/``, the per-arm summaries
to ``$PI_DATA/work/tts/2_probe/fit_cv3/`` and ``results/layers_cv3.json``
(fig:probe, TTS panel).
"""

import argparse
import importlib.util
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tts_paths

from phonint import paths
from phonint import probe
from phonint.data import ipapack

SECTION = "2_probe"
MODEL = "cv3"
PRIMARY = 7
CORE = paths.REPO / "experiments" / SECTION


def acts_path(model=MODEL):
    return tts_paths.work(SECTION, f"acts_{model}.pt")


def fit_dir(model=MODEL):
    return tts_paths.work(SECTION, f"fit_{model}")


class _Results:
    """``phonint.paths`` with results written to the TTS section."""

    def __getattr__(self, name):
        return getattr(paths, name)

    def results(self, section):
        return tts_paths.results(section)

    def work(self, section, *parts, make=True):
        return tts_paths.work(section, *parts, make=make)


def _core(name):
    spec = importlib.util.spec_from_file_location(name, CORE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    ipapack.MODELS = (*ipapack.MODELS, MODEL)
    probe.PRIMARY = {**probe.PRIMARY, MODEL: PRIMARY}
    fit = _core("02_fit")
    fit.acts_path, fit.fit_dir = acts_path, fit_dir
    layers = _core("03_layers")
    layers.paths = _Results()
    argv = sys.argv
    try:
        sys.argv = [argv[0], "--model", MODEL, "--workers", str(a.workers)]
        fit.main()
        sys.argv = [argv[0], "--model", MODEL]
        layers.main()
    finally:
        sys.argv = argv


if __name__ == "__main__":
    main()
