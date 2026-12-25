"""Transcribes one code-switched clip with and without WLE.

Usage:
  python examples/quickstart.py --model xeus [--clip English__german__05]

Loads a recognizer and its released language subspace, joins the two halves
of one Spliced FLEURS clip into one input and prints, per half, the reference
IPA and the half read off the whole transcript, unedited and under WLE, with
the recall of the half's unshared phonemes (lenient: kept, or replaced by a
phoneme the other language lacks).

Needs the prepared Spliced FLEURS audio (``scripts/build_spliced_fleurs.py``)
and the released bases under ``$PI_DATA/release``.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from phonint import ctc
from phonint import models
from phonint import recall
from phonint import subspace
from phonint import wle
from phonint.data import spliced_fleurs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="xeus", choices=("xeus", "powsm"))
    ap.add_argument("--clip", default="English__german__05")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    clip = spliced_fleurs.clips()[a.clip]
    _, (_, _, src) = spliced_fleurs.cell_inputs(clip, "tog")
    y, _ = spliced_fleurs.input_audio(src)
    spec = spliced_fleurs.unshared()[
        spliced_fleurs.pair_key(clip["lang_a"], clip["lang_b"])
    ]

    mod = models.get(a.model)
    m = mod.load(a.device)
    sr = spliced_fleurs.SR
    with wle.WLE(mod, m, subspace.load_blocks(a.model)) as w:
        plain = w.decoder.from_ids(
            ctc.collapse(w.ctc_ids(y, sr), w.decoder.blank)
        )
        edited = w.transcribe(y, sr)

    key = spliced_fleurs.whole_key(src)
    reads = {
        name: spliced_fleurs.transcripts(
            {"alone": {}, "whole": {key: hyp}}, clip, "tog"
        )
        for name, hyp in (("plain", plain), ("WLE", edited))
    }
    print(f"{a.model}, clip {a.clip}: {clip['lang_a']} | {clip['lang_b']}")
    for i, side in enumerate(spliced_fleurs.SIDES):
        h = clip["halves"][side]
        lang, other = h["lang"], spliced_fleurs.partner(clip, side)
        print(f"\n{lang} half")
        print(f"  {'reference':9s} {''.join(h['phones'])}")
        for name, rows in reads.items():
            hyp = rows[i][2]
            r = recall.score_span(
                h["phones"],
                hyp,
                spec["unshared"][lang],
                spec["inventory"][other],
                spec["unshared"][other],
            )
            print(
                f"  {name:9s} {''.join(hyp)}  "
                f"(unshared recall {r['lenient']:.2f})"
            )


if __name__ == "__main__":
    main()
