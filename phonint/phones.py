"""Phone sequences: alignment and reading spans off a whole transcript.

Alignment is Needleman-Wunsch with unit costs on base symbols (the first
character once length, tie and nasal marks are removed); the tokens returned
are the raw ones.
"""

import collections
import unicodedata


def base_fold(sym):
    """Returns the first character of ``sym`` without combining marks."""
    s = "".join(
        c
        for c in unicodedata.normalize("NFD", sym)
        if not unicodedata.combining(c) and c not in "ːˑ̯̃"
    )
    return s[:1] or sym


def merge_hyp(phones):
    """Merges the codepoint variants ʀ/ʁ and g/ɡ."""
    if phones is None:
        return None
    return [p.replace("ʀ", "ʁ").replace("g", "ɡ") for p in phones]


def align(hyp, gold):
    """Aligns a transcript to a reference.

    Returns:
      Columns ``(kind, gold_index, hyp_token)``, ``kind`` one of ``ok``,
      ``sub``, ``ins``, ``del``. An insertion takes the preceding gold index
      (-1 before the first).
    """
    H, G = [base_fold(x) for x in hyp], [base_fold(x) for x in gold]
    n, m = len(H), len(G)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (H[i - 1] != G[j - 1]),
            )
    i, j, cols = n, m, []
    while i > 0 or j > 0:
        diag = i > 0 and j > 0
        if diag and dp[i][j] == dp[i - 1][j - 1] + (H[i - 1] != G[j - 1]):
            kind = "sub" if H[i - 1] != G[j - 1] else "ok"
            cols.append((kind, j - 1, hyp[i - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            cols.append(("ins", j - 1, hyp[i - 1]))
            i -= 1
        else:
            cols.append(("del", j - 1, None))
            j -= 1
    return cols[::-1]


def columns(gold, hyp):
    """Realized token per gold position (None if deleted) and leftovers.

    A gold position with no ok/sub column takes an insertion on its index.
    """
    realized = [None] * len(gold)
    have = [False] * len(gold)
    ins_at = collections.defaultdict(list)
    for kind, gi, tok in align(hyp, gold):
        if kind in ("ok", "sub") and 0 <= gi < len(gold):
            realized[gi], have[gi] = tok, True
        elif kind == "ins":
            ins_at[gi].append(tok)
    loose = []
    for gi in sorted(ins_at):
        toks = ins_at[gi]
        if 0 <= gi < len(gold) and not have[gi]:
            realized[gi], have[gi] = toks[0], True
            toks = toks[1:]
        loose.extend(toks)
    return realized, loose


def span_transcript(gold, hyp, lo, hi):
    """Returns the tokens of ``hyp`` that align to ``gold[lo:hi]``."""
    realized, _ = columns(list(gold), list(hyp))
    out = [(i, realized[i]) for i in range(lo, hi) if realized[i] is not None]
    for kind, gi, tok in align(hyp, gold):
        gi = max(gi, 0)
        if kind == "ins" and lo <= gi < hi and realized[gi] != tok:
            out.append((gi, tok))
    return [t for _, t in sorted(out, key=lambda x: x[0])]


def spans_of(words):
    """Returns ``[lo, hi, lang]`` runs over the flat phones of ``words``."""
    out, i = [], 0
    for w in words:
        n = len(w["phones"])
        if out and out[-1][2] == w["lang"]:
            out[-1][1] += n
        else:
            out.append([i, i + n, w["lang"]])
        i += n
    return out
