"""CosyVoice3 speech tokens of every probe utterance (CPU).

Usage:
  python tts/experiments/2_probe/01_tokens.py [--workers 16]

The tokenizer is CosyVoice3's own: whisper's 128-bin log-mel of the 16 kHz
clip (scaled to -23 dBFS, as every probe instrument reads it) fed to
``speech_tokenizer_v3.onnx`` on the CPU, one thread per process. Utterances
the TTS was trained on are left out of the test split, so only those with a
text in ``metadata/probe_text.jsonl.gz`` are tokenized.

Writes ``$PI_DATA/work/tts/2_probe/tokens_probe.jsonl`` ({utt, tokens}).
"""

import argparse
import concurrent.futures
import multiprocessing
import os
import pathlib
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import model
from phonint_tts import paths as tpaths
from phonint_tts import readout

from phonint import paths
from phonint.data import ipapack

SECTION = "2_probe"
MAX_SEC = 30
_S = {}


def session():
    import onnxruntime

    o = onnxruntime.SessionOptions()
    o.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
    )
    o.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(
        str(model.base_dir() / "speech_tokenizer_v3.onnx"),
        sess_options=o,
        providers=["CPUExecutionProvider"],
    )


def tokenize(sess, wav):
    """Speech tokens of a 16 kHz float32 waveform."""
    import numpy as np
    import torch
    import whisper

    if len(wav) / ipapack.SR > MAX_SEC:
        raise SystemExit("the tokenizer takes at most 30 s of audio")
    feat = whisper.log_mel_spectrogram(
        torch.from_numpy(np.ascontiguousarray(wav)).view(1, -1), n_mels=128
    )
    i0, i1 = (x.name for x in sess.get_inputs())
    out = sess.run(
        None,
        {i0: feat.numpy(), i1: np.array([feat.shape[2]], dtype=np.int32)},
    )[0]
    return [int(t) for t in out.flatten().tolist()]


def one(row):
    import torch

    if "sess" not in _S:
        torch.set_num_threads(1)
        _S["sess"] = session()
    wav, _ = ipapack.load(row)
    return {"utt": row["utt"], "tokens": tokenize(_S["sess"], wav)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    text = readout.probe_texts()
    rows = sorted(
        (r for r in ipapack.manifest() if r["utt"] in text),
        key=lambda r: r["utt"],
    )
    ctx = multiprocessing.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(
        a.workers, mp_context=ctx
    ) as ex:
        out = list(ex.map(one, rows, chunksize=16))
    p = paths.write_jsonl(tpaths.work(SECTION, "tokens_probe.jsonl"), out)
    print(f"{len(out)} utterances -> {p}")


if __name__ == "__main__":
    main()
