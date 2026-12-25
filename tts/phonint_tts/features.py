"""IPA string to one 24-dimensional PanPhon feature row per phone.

The string is segmented with ipatok; a token PanPhon splits into k segments
contributes k rows, and a token PanPhon does not cover contributes one zero row,
so ``len(phones) == len(feats)`` always. ASCII ``g`` is read as ``ɡ``.

``language="german"`` reads ``ʀ`` as ``ʁ``, the symbol every German training
utterance carried; every other call leaves the string as written.
"""

import unicodedata

import ipatok
import numpy as np
import panphon

_FT = panphon.FeatureTable()
NUM_FEATS = len(_FT.names)
_NORM = {"g": "ɡ"}
_LANG_SUBST = {"german": {"ʀ": "ʁ"}}


def _norm(s):
    s = unicodedata.normalize("NFC", s)
    return "".join(_NORM.get(c, c) for c in s)


def ipa_to_features(text, language=None):
    """Returns ``(phones, feats)``: a list of n phones and an (n, 24) array.

    Args:
      text: An IPA string without spaces.
      language: A training-language label; only ``"german"`` changes the input.
    """
    s = _norm(text)
    for a, b in _LANG_SUBST.get(language, {}).items():
        s = s.replace(a, b)
    phones, rows = [], []
    for tok in ipatok.tokenise(s, replace=True, tones=True, strict=False):
        fv = _FT.word_to_vector_list(tok, numeric=True)
        if not fv:
            fv = [np.zeros(NUM_FEATS, np.float32)]
        for v in fv:
            phones.append(tok)
            rows.append(np.asarray(v, np.float32))
    if not rows:
        return phones, np.zeros((0, NUM_FEATS), np.float32)
    return phones, np.stack(rows)
