"""Reads the block 7 probe at every emit row of every generation (GPU).

Usage:
  CUDA_VISIBLE_DEVICES=0 python tts/experiments/2_probe/04_read.py \
      --set switchlingua|spliced [--shard 0/1]

The generations are the TTS interference renders (``readout.read_tokens``).
Each one's tokens are teacher-forced from its input features
(``hidden.forward``), and the probe of ``03_fit.py`` (``cv3``, main arm,
block 7) gives 16 class probabilities at the emit rows j = 1..T-1. A
teacher-forced state equals the state the model had while generating the
same tokens. Resumable: an existing read is skipped.

Writes ``$PI_DATA/work/tts/2_probe/reads_<set>/<name>.npz`` with ``P``
((T-1, 16) float16) and the ``tokens`` it was read from.
"""

import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import readout

from phonint import probe


def read(tts, pr, feats, tokens):
    """Returns (T-1, 16) float16 probabilities of one generation."""
    from phonint_tts import hidden

    H = hidden.forward(tts, feats, tokens, layers=(readout.LAYER,))
    rows = hidden.emit_rows(len(feats), 1, len(tokens))
    return pr.proba(H[0, rows, :]).astype(np.float16)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=readout.SETS)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i, n = (int(x) for x in a.shard.split("/"))

    toks = readout.read_tokens(a.set)
    od = readout.read_dir(a.set)
    todo = [
        toks[k] for k in sorted(toks)[i::n] if not (od / f"{k}.npz").exists()
    ]
    print(f"{a.set} {a.shard}: {len(todo)} to read", flush=True)
    if not todo:
        return

    from phonint_tts import generate
    from phonint_tts import model

    pr = probe.load(readout.MODEL, readout.LAYER)
    generate.seed_all(42)
    tts = model.load()
    for k, rec in enumerate(todo, 1):
        P = read(tts, pr, readout.feats(rec), rec["tokens"])
        np.savez(
            od / f"{rec['name']}.npz",
            P=P,
            tokens=np.asarray(rec["tokens"], dtype=np.int64),
        )
        if k % 100 == 0:
            print(f"  {k}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
