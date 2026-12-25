"""Greedy CTC decoding."""

import numpy as np


def collapse(ids, blank):
    """Collapses repeats and drops blanks from per-frame ids."""
    out, prev = [], -1
    for i in ids:
        i = int(i)
        if i != prev and i != blank:
            out.append(i)
        prev = i
    return out


def greedy_ids(logp, blank):
    """Returns the greedy token ids of ``(T, V)`` log-probabilities."""
    return collapse(np.asarray(logp).argmax(1), blank)
