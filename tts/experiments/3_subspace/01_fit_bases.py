"""Fits the language subspace of every editable block of the TTS's LM.

Usage:
  python tts/experiments/3_subspace/01_fit_bases.py [--workers 8]

Runs the recognizers' fit (``experiments/3_subspace/01_fit_bases.py``)
unchanged on the speech-token rows of ``work/tts/2_probe/acts_cv3.pt`` (from
``tts/experiments/2_probe/03_acts.py``), training utterances only. Writes
``release/bases/cv3/{whitened,raw}_L<b>`` for blocks 0 to 22; block 23's output
is taken before the final norm and gets no basis.
"""

import argparse
import importlib.util
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tts_paths
from phonint_tts import steering

from phonint import paths
from phonint import subspace

MODEL = "cv3"
CORE = paths.REPO / "experiments" / "3_subspace" / "01_fit_bases.py"


class _Paths:
    """``phonint.paths`` with the probe's work directory under ``work/tts``."""

    def __getattr__(self, name):
        return getattr(paths, name)

    def work(self, section, *parts, make=True):
        return tts_paths.work(section, *parts, make=make)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()

    subspace.START = {**subspace.START, MODEL: steering.START}
    subspace.N_BLOCKS = {**subspace.N_BLOCKS, MODEL: steering.BLOCKS[-1] + 1}
    spec = importlib.util.spec_from_file_location("fit_bases", CORE)
    fit = importlib.util.module_from_spec(spec)
    sys.modules["fit_bases"] = fit
    spec.loader.exec_module(fit)
    fit.paths = _Paths()
    argv = sys.argv
    try:
        sys.argv = [
            argv[0],
            "--model",
            MODEL,
            "--workers",
            str(a.workers),
            "--threads",
            str(a.threads),
        ]
        fit.main()
    finally:
        sys.argv = argv


if __name__ == "__main__":
    main()
