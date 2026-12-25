"""The TTS LM's hidden states at speech-token rows of the probe utterances.

Usage:
  CUDA_VISIBLE_DEVICES=0 python tts/experiments/2_probe/02_acts.py \
      [--shards 0-15]

Per utterance: the input is ``features.ipa_to_features(text, language)``
with the utterance's training language (stored at float16 precision, as the
model was trained), its speech tokens from ``01_tokens.py`` are teacher-forced,
and 10 emit rows j >= 1 are drawn per utterance (seeded by the utterance id).
Every layer, -1 (input embedding) to 23 (final norm), is kept at float16.
``meta.phone`` is the input token ``t<id>`` of the row, the unit by which the
fit marks rows as uninformative.

Utterances are sorted by id and dealt to 16 shards (utterance k to shard
k mod 16); each shard is written on its own, and the shards are concatenated
in order into ``$PI_DATA/work/tts/2_probe/acts_cv3.pt`` once all exist.
"""

import argparse
import pathlib
import random
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tpaths
from phonint_tts import readout

from phonint import paths
from phonint import probe
from phonint.data import ipapack

SECTION = "2_probe"
N_SHARDS = 16
PER_UTT = 10


def positions(utt, n_tok):
    """The drawn token indices j >= 1 of one utterance, sorted."""
    rng = random.Random(f"{probe.SEED}:{utt}")
    return sorted(rng.sample(range(1, n_tok), min(PER_UTT, n_tok - 1)))


def shard_path(i):
    return tpaths.work(SECTION, "acts_cv3", f"s{i}of{N_SHARDS}.pt")


def acts_path():
    return tpaths.work(SECTION, "acts_cv3.pt")


def rows():
    text = readout.probe_texts()
    return sorted(
        (r for r in ipapack.manifest() if r["utt"] in text),
        key=lambda r: r["utt"],
    )


def run_shard(tts, i, text, tokens):
    from phonint_tts import features
    from phonint_tts import hidden
    import torch

    vecs, meta = [], []
    for row in rows()[i::N_SHARDS]:
        u = row["utt"]
        _, f = features.ipa_to_features(text[u], language=row["lang"])
        f = np.asarray(f, dtype=np.float16).astype(np.float32)
        tk = tokens[u]
        H = hidden.forward(tts, f, tk)
        for j in positions(u, len(tk)):
            vecs.append(H[:, len(f) + 1 + j, :].astype(np.float16))
            meta.append(
                {
                    "utt": u,
                    "lang": row["lang"],
                    "phone": f"t{tk[j - 1]}",
                    "pos": j,
                }
            )
    torch.save(
        {"X": torch.from_numpy(np.stack(vecs)), "meta": meta},
        str(shard_path(i)),
    )
    print(f"shard {i}: {len(meta)} rows -> {shard_path(i)}", flush=True)


def merge():
    from phonint_tts import hidden
    import torch

    parts = [
        torch.load(str(shard_path(i)), weights_only=False)
        for i in range(N_SHARDS)
    ]
    out = {
        "X": torch.cat([p["X"] for p in parts]),
        "layers": list(hidden.LAYERS),
        "meta": [m for p in parts for m in p["meta"]],
    }
    torch.save(out, str(acts_path()))
    print(f"{tuple(out['X'].shape)} -> {acts_path()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shards", default=f"0-{N_SHARDS - 1}")
    a = ap.parse_args()
    lo, _, hi = a.shards.partition("-")
    todo = [
        i
        for i in range(int(lo), int(hi or lo) + 1)
        if not shard_path(i).exists()
    ]
    if todo:
        from phonint_tts import generate
        from phonint_tts import model

        generate.seed_all(42)
        tts = model.load()
        text = readout.probe_texts()
        tokens = {
            r["utt"]: r["tokens"]
            for r in paths.read_jsonl(
                tpaths.work(SECTION, "tokens_probe.jsonl")
            )
        }
        for i in todo:
            run_shard(tts, i, text, tokens)
    if all(shard_path(i).exists() for i in range(N_SHARDS)):
        merge()


if __name__ == "__main__":
    main()
