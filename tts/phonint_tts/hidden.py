"""Hidden states of one teacher-forced forward.

The input is ``[sos] + proj(features) + [task] + speech_embedding(tokens)``:
phoneme i sits at row 1 + i, and speech token j is emitted by row n + 1 + j
(row n + 1 is ``[task]``, which emits token 0). Layer k is
``hidden_states[k + 1]``: k = -1 is the input embedding, k = 0..22 the output
of block k, and k = 23 the output of the final norm.
"""

import numpy as np
import torch

from phonint_tts import generate

LAYERS = tuple(range(-1, 24))


def forward(tts, feats, tokens, layers=LAYERS):
    """Returns (len(layers), n + 2 + len(tokens), 896) float32 hidden states."""
    with torch.inference_mode():
        x = generate.prefix(tts, feats, tokens)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=tts.dev)
        out = tts.hf(
            inputs_embeds=x,
            attention_mask=mask,
            output_hidden_states=True,
            return_dict=True,
        )
        h = torch.stack([out.hidden_states[k + 1][0] for k in layers], dim=0)
    return h.float().cpu().numpy()


def emit_rows(n_phones, tok_lo, tok_hi):
    """Rows emitting tokens j in ``[max(tok_lo, 1), tok_hi)``."""
    return np.arange(n_phones + 1 + max(tok_lo, 1), n_phones + 1 + tok_hi)
