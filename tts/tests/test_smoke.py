"""Loads the adapter, generates one short IPA string on the GPU and vocodes it.

Run in the TTS environment:
  CUDA_VISIBLE_DEVICES=0 python -m pytest tts/tests/test_smoke.py

The adapter comes from ``PI_TTS_ADAPTER`` or
``moranyanuka/cv3-panphon-lora``.
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from phonint_tts import features
from phonint_tts import generate
from phonint_tts import hidden
from phonint_tts import model

IPA = "bɔ̃ʒuʁ"


def test_features():
    phones, feats = features.ipa_to_features(IPA)
    assert len(phones) == len(feats) == 5
    assert feats.shape == (5, features.NUM_FEATS) == (5, 24)
    assert features.ipa_to_features("ʀ", "german")[0] == ["ʁ"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_generate_and_vocode():
    tts = model.load()
    _, feats = features.ipa_to_features(IPA)
    tokens = generate.generate(tts, feats, seed=0)
    assert 0 < len(tokens) <= generate.MAX_TOK_PER_PHONE * len(feats)
    assert tokens == generate.generate(tts, feats, seed=0)
    wav = generate.vocode(tts, tokens)
    assert tts.sample_rate == 24000
    assert wav.dtype == np.float32 and wav.ndim == 1
    assert len(wav) == len(tokens) * tts.sample_rate // model.TOK_HZ
    h = hidden.forward(tts, feats, tokens, layers=(-1, 7, 23))
    assert h.shape == (3, len(feats) + 2 + len(tokens), model.D)
    assert np.isfinite(h).all()
