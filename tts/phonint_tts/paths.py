"""Where the TTS module reads and writes, under the data root ``$PI_DATA``."""

import pathlib

from phonint import paths

TTS_DIR = pathlib.Path(__file__).resolve().parents[1]


def work(section, *parts, make=True):
    """Returns ``$PI_DATA/work/tts/<section>/<parts>`` for intermediates."""
    return paths.work("tts", section, *parts, make=make)


def results(section):
    """Returns the tracked results directory ``tts/experiments/<section>``."""
    p = TTS_DIR / "experiments" / section / "results"
    p.mkdir(parents=True, exist_ok=True)
    return p
