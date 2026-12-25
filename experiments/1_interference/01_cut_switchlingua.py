"""Cuts each SwitchLingua recording into its language spans.

Usage:
  python experiments/1_interference/01_cut_switchlingua.py

Writes 16-bit wav at the recording's own rate to
``$PI_DATA/switchlingua/spans/<key>__<i>.wav``.
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import audio
from phonint import paths
from phonint.data import switchlingua


def main():
    paths.data("switchlingua", "spans", make=True)
    n = 0
    for k, e in sorted(switchlingua.items().items()):
        outs = [
            switchlingua.span_audio_path(k, i) for i in range(len(e["runs"]))
        ]
        if all(o.exists() for o in outs):
            continue
        y, sr = audio.load(switchlingua.source_path(e), pcm16=True)
        for (t0, t1, _), o in zip(e["runs"], outs, strict=True):
            audio.write_wav(o, y[int(round(t0 * sr)) : int(round(t1 * sr))], sr)
            n += 1
    print(f"{n} span files written")


if __name__ == "__main__":
    main()
