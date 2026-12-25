"""Word error rate of code-switched transcripts, span by span.

One normalizer for reference and hypothesis in every language, a word-level
Levenshtein alignment, and the attribution of its columns to language spans:
a substitution or deletion belongs to the span of its reference word, an
insertion to the span of the preceding reference word (a leading insertion to
the first span). Span errors therefore sum to the whole edit distance.
"""

import re
import unicodedata

MODEL = "large-v3"
DECODE_OPTS = {
    "language": None,
    "task": "transcribe",
    "temperature": 0.0,
    "beam_size": 5,
    "condition_on_previous_text": False,
    "fp16": True,
    "word_timestamps": True,
}
IMPLICIT_OPTS = {
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "clip_timestamps": "0",
    "hallucination_silence_threshold": None,
    "initial_prompt": None,
}
SCRIPTS = ("DEVANAGARI", "HANGUL")

_APOS = re.compile(r"(?<=\w)'(?=\w)")
_APOS_FOLD = str.maketrans(
    {"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u00b4": "'"}
)


def norm(s):
    """Returns the tokens of ``s``: NFC, casefolded, punctuation removed.

    Every character of Unicode category P or S becomes a space, except an
    apostrophe between two letters. Combining marks are kept.
    """
    s = unicodedata.normalize("NFC", s or "").casefold().translate(_APOS_FOLD)
    keep = {m.start() for m in _APOS.finditer(s)}
    out = [
        " " if unicodedata.category(c)[0] in "PS" and i not in keep else c
        for i, c in enumerate(s)
    ]
    return "".join(out).split()


def align(hyp, ref):
    """Returns Levenshtein columns ``(kind, ref_index, hyp_token)``.

    ``kind`` is ``ok``, ``sub``, ``ins`` or ``del``; an insertion carries the
    index of the reference token it follows (-1 before the first). The
    backtrace prefers the diagonal.
    """
    n, m = len(hyp), len(ref)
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
                dp[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]),
            )
    i, j, cols = n, m, []
    while i > 0 or j > 0:
        diag = i > 0 and j > 0
        if diag and dp[i][j] == dp[i - 1][j - 1] + (hyp[i - 1] != ref[j - 1]):
            kind = "sub" if hyp[i - 1] != ref[j - 1] else "ok"
            cols.append((kind, j - 1, hyp[i - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            cols.append(("ins", j - 1, hyp[i - 1]))
            i -= 1
        else:
            cols.append(("del", j - 1, None))
            j -= 1
    return cols[::-1]


def errors(cols):
    return sum(1 for k, _, _ in cols if k != "ok")


def attribute(cols, bounds):
    """Splits alignment columns among reference spans ``[(lo, hi), ...]``.

    Returns:
      Per span ``{"cols": [...], "hyp": [tokens]}``; the column lists
      partition ``cols``.
    """

    def span_of(j):
        if j < 0:
            return 0
        for s, (lo, hi) in enumerate(bounds):
            if lo <= j < hi:
                return s
        raise ValueError(f"Reference index {j} outside every span {bounds}.")

    out = [{"cols": [], "hyp": []} for _ in bounds]
    for col in cols:
        s = span_of(col[1])
        out[s]["cols"].append(col)
        if col[2] is not None:
            out[s]["hyp"].append(col[2])
    return out


def distance(ref, hyp):
    """Word edit distance by jiwer, an independent check on `align`."""
    import jiwer

    if not hyp or not ref:
        return max(len(ref), len(hyp))
    o = jiwer.process_words(" ".join(ref), " ".join(hyp))
    return o.substitutions + o.deletions + o.insertions


def read_off(hyp, refs):
    """Aligns one hypothesis to concatenated span references.

    Args:
      hyp: hypothesis tokens of the whole clip.
      refs: reference tokens per span, in order.

    Returns:
      Per span ``(errors, hypothesis tokens)``. Each span's errors equal
      jiwer's distance for its stretch, and they sum to the whole distance.
    """
    whole = [t for r in refs for t in r]
    bounds, lo = [], 0
    for r in refs:
        bounds.append((lo, lo + len(r)))
        lo += len(r)
    cols = align(hyp, whole)
    parts = attribute(cols, bounds)
    out = [(errors(p["cols"]), p["hyp"]) for p in parts]
    if (
        [t for _, h in out for t in h] != list(hyp)
        or sum(e for e, _ in out) != errors(cols)
        or errors(cols) != distance(whole, hyp)
    ):
        raise SystemExit(f"Span errors do not partition the distance: {refs}")
    for (e, h), r in zip(out, refs, strict=True):
        if e != distance(r, h):
            raise SystemExit(f"A span's errors differ from jiwer's: {r}")
    return out


def self_test():
    """Known answers for the normalizer and the attribution rule."""
    hi = "मैं ज़रूर स्कूल जाऊँगा।"
    assert norm(hi) == ["मैं", "ज़रूर", "स्कूल", "जाऊँगा"], "Devanagari marks"
    assert norm("It's l'école, don’t") == ["it's", "l'école", "don't"]
    assert norm("") == [] and errors(align([], ["a", "b"])) == 2
    refs = [["a", "b"], ["c", "d"]]
    cases = [
        (["x", "a", "b", "c", "d"], [["x", "a", "b"], ["c", "d"]], [1, 0]),
        (["a", "b", "x", "c", "d"], [["a", "b", "x"], ["c", "d"]], [1, 0]),
        (["a", "b", "c", "d", "x"], [["a", "b"], ["c", "d", "x"]], [0, 1]),
        (["a", "c", "d"], [["a"], ["c", "d"]], [1, 0]),
        (["a", "b", "y", "d"], [["a", "b"], ["y", "d"]], [0, 1]),
    ]
    for hyp, want_hyp, want_err in cases:
        got = read_off(hyp, refs)
        assert [h for _, h in got] == want_hyp, (hyp, got)
        assert [e for e, _ in got] == want_err, (hyp, got)


def assert_no_text(text, references):
    """Fails if ``text`` holds reference text.

    Reference text is any four-word run of a reference, or Devanagari or
    Hangul: tracked results carry aggregates only.
    """
    if any(any(s in unicodedata.name(c, "") for s in SCRIPTS) for c in text):
        raise SystemExit("Results hold Devanagari or Hangul text.")
    for words in references:
        for seq in (words, norm(" ".join(words))):
            for i in range(len(seq) - 3):
                if " ".join(seq[i : i + 4]) in text:
                    raise SystemExit("Results hold reference text.")
