"""The recognizers behind one interface.

Each module defines ``name``, ``SR``, ``FRAME_SEC``, ``load``, ``blocks``,
``n_blocks``, ``n_frames`` and ``encode``.
"""

import importlib

NAMES = ("powsm", "xeus", "whisper")


def get(name):
    if name not in NAMES:
        raise SystemExit(f"Unknown model {name!r}; expected one of {NAMES}.")
    return importlib.import_module(f"{__name__}.{name}")
