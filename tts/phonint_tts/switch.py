"""SwitchLingua sentences as TTS input, chunk plans, and scoring of renders.

Each of the 288 sentences is given to the model as the IPA of its words, one
string; its language spans are the word runs of one language. A render of the
whole sentence is cut at the language boundary on forced-aligner word times
and each span transcribed alone; a span rendered alone is transcribed whole.
"""

import collections

from phonint import interference
from phonint import paths
from phonint import recall
from phonint import stats
from phonint.data import switchlingua
from phonint_tts import paths as tpaths

LABEL = {
    "en": "English",
    "de": "german",
    "es": "es",
    "fr": "fr",
    "hi": "hi_in",
    "it": "italian",
    "ko": "ko_kr",
}
SEEDS = (0, 1, 2, 3)


def items():
    """Returns ``{key: item}`` with ``ipa`` and phone ``spans`` added."""
    out = {}
    for k, e in switchlingua.items().items():
        out[k] = {
            **e,
            "key": k,
            "ipa": "".join(p for w in e["words"] for p in w["phones"]),
            "spans": [tuple(s) for s in switchlingua.spans(e)],
        }
    return out


def item_feats(e):
    """Returns ``(phones, feats)`` of the whole sentence, one call."""
    from phonint_tts import features

    ph, f = features.ipa_to_features(e["ipa"])
    if len(ph) != e["spans"][-1][1]:
        raise SystemExit(
            f"{e['key']}: {len(ph)} phones, spans end at {e['spans'][-1][1]}"
        )
    return ph, f


def word_bounds(e):
    b = [0]
    for w in e["words"]:
        if w["phones"]:
            b.append(b[-1] + len(w["phones"]))
    return b


def _langs(e, lo, hi):
    return "+".join(lg for slo, shi, lg in e["spans"] if slo < hi and shi > lo)


def plan_spans(e):
    """One chunk per language span; the window is the chunk."""
    return [
        {"lo": lo, "hi": hi, "wlo": lo, "whi": hi, "lang": lg, "wlang": lg}
        for lo, hi, lg in e["spans"]
    ]


def plan_windows(e, n):
    """Chunks of about n/2 phonemes, each with a window of about n phonemes.

    A chunk closes at the first word boundary at least n/2 phonemes from its
    start; a tail shorter than n/4 joins the previous chunk. Its window reaches
    n/4 phonemes past each end, moved to the nearest word boundary (a tie goes
    to the wider window) and clipped to the sentence.
    """
    if n % 4:
        raise ValueError(f"window width {n} is not a multiple of 4")
    half, reach = n // 2, n // 4
    b = word_bounds(e)
    total = b[-1]
    cuts, start = [0], 0
    while start < total:
        end = next(x for x in b if x >= min(start + half, total))
        if total - end < half / 2:
            end = total
        cuts.append(end)
        start = end
    out = []
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        wlo = (
            min(b, key=lambda y: (abs(y - (lo - reach)), y))
            if lo - reach > 0
            else 0
        )
        whi = (
            min(b, key=lambda y: (abs(y - (hi + reach)), -y))
            if hi + reach < total
            else total
        )
        wlo, whi = min(wlo, lo), max(whi, hi)
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "wlo": wlo,
                "whi": whi,
                "lang": _langs(e, lo, hi),
                "wlang": _langs(e, wlo, whi),
            }
        )
    return out


def label(lang):
    """The training-language label of a span language."""
    return LABEL[lang]


def arm_dir(arm, make=True):
    return tpaths.work("switchlingua", arm, make=make)


def read_spans(arm):
    """Returns ``{key: {seed: spans}}`` from ``<arm>/spans.jsonl``."""
    out = collections.defaultdict(dict)
    for r in paths.read_jsonl(arm_dir(arm, make=False) / "spans.jsonl"):
        out[r["key"]][r["seed"]] = r["spans"]
    return out


def read_renders(arm):
    """Returns the render records of an arm, ``[{key, seed, chunks, ...}]``."""
    out = []
    for f in sorted(arm_dir(arm, make=False).glob("tokens/*.jsonl")):
        out += paths.read_jsonl(f)
    return out


def _recording(e, spans, spec):
    runs = e["spans"]
    if len(spans) != len(runs) or any(
        s["lang"] != r[2] for s, r in zip(spans, runs, strict=True)
    ):
        return None
    g = switchlingua.gold(e)
    return interference.recording_tiers(
        [
            (lg, g[lo:hi], s["phones"])
            for s, (lo, hi, lg) in zip(spans, runs, strict=True)
        ],
        spec,
    )


def _shared_base(reps, langs):
    """r_min of shared recall counting a same-base substitution as kept."""
    vals = {lang: [] for lang in langs}
    for r in reps:
        if r is None:
            continue
        for lang in langs:
            t = r.get(lang)
            if t is None:
                continue
            tot = hit = 0
            for tier in ("shared", "rare"):
                c = t["tiers"][tier]
                tot += c["tot"]
                hit += c["exact"] + c["base_match"]
            if tot:
                vals[lang].append(hit / tot)
    avg = {
        lang: (stats.seqsum(v) / len(v) if v else None)
        for lang, v in vals.items()
    }
    if any(v is None for v in avg.values()):
        return None
    return min(avg.values())


def cells(arm, its, spec):
    """Returns ``{key: interference.cell}`` with ``shared_base`` added.

    The seeds of a sentence are its repeated decodes, averaged before the
    worse span is taken.
    """
    store = read_spans(arm)
    out = {}
    for k in sorted(its):
        if k not in store:
            continue
        e = its[k]
        s = spec[e["pair"]]
        reps = [_recording(e, sp, s) for _, sp in sorted(store[k].items())]
        c = interference.cell(reps, list(s["unshared"]))
        if c is not None:
            c["shared_base"] = _shared_base(reps, list(s["unshared"]))
            out[k] = c
    return out


def unshared(its):
    recall.check_minor_marks(
        collections.Counter(
            p for e in its.values() for p in switchlingua.gold(e)
        )
    )
    return switchlingua.unshared(its)


def compare(sep, tog):
    """`interference.compare` plus the drop of ``shared_base``."""
    out = interference.compare(sep, tog)
    ctl = _base_keys(sep, tog)
    out["shared_base"] = stats.boot(
        interference.drop(sep, tog, "shared_base", ctl)
    )
    out["shared_base_rel"] = stats.boot_rel(
        interference.drop_rel(sep, tog, "shared_base", ctl)
    )
    return out


def levels(c, ref=None):
    """`interference.levels`, with ``shared_base`` added.

    ``shared_base`` is averaged over the sentences scored in both ``c`` and
    ``ref`` (the SEP cells).
    """
    out = interference.levels(c, shared_keys=interference.control_keys(c))
    keys = _base_keys(c, c if ref is None else ref)
    out["shared_base"] = stats.boot([(k, c[k]["shared_base"]) for k in keys])
    return out


def _base_keys(a, b):
    return [
        k
        for k in interference.control_keys(a, b)
        if a[k]["shared_base"] is not None and b[k]["shared_base"] is not None
    ]


def contrast(sep, a, b):
    """Paired per sentence: Δ(a) − Δ(b) = r_min(b) − r_min(a), lenient."""
    keys = sorted(
        k
        for k in set(sep) & set(a) & set(b)
        if all(c[k]["lenient"] is not None for c in (sep, a, b))
    )
    return stats.boot([(k, b[k]["lenient"] - a[k]["lenient"]) for k in keys])


ARMS = {
    "chunks_span": {"plan": "spans", "target": None},
    "chunks_fixed": {"plan": "win", "n": 24, "target": None},
    "wle_fixed": {"plan": "win", "n": 24, "target": "alone"},
    "wle_fixed_random": {"plan": "win", "n": 24, "target": "alone", "rand": 1},
    "wle_span": {"plan": "spans", "target": "alone"},
    "wle_span_random": {"plan": "spans", "target": "alone", "rand": 1},
    "oracle": {"plan": "spans", "target": "centroid"},
    "oracle_random": {"plan": "spans", "target": "centroid", "rand": 1},
}
BLOCKS = tuple(range(14, 23))
RANK = 15
D = 896


def plan(e, arm):
    s = ARMS[arm]
    return plan_spans(e) if s["plan"] == "spans" else plan_windows(e, s["n"])


def est_seed(seed, i):
    """The seed of the window generation before chunk i."""
    return 7_000_003 + 1009 * int(seed) + int(i)


class Editor:
    """The edit bases, targets and hooks of the chunked arms, built once.

    The basis is the TTS's whitened subspace at rank 15, blocks 14 to 22
    (``$PI_DATA/release/bases/cv3/whitened_L<b>``); the random control is an
    orthonormal rank-15 basis per block, seed ``1000 + b``.
    """

    def __init__(self, tts, root=None):
        import numpy as np

        from phonint import subspace
        from phonint_tts import edit

        self.real, self.cents, self.classes = {}, {}, None
        for b in BLOCKS:
            bs = subspace.load("cv3", b, "whitened", root)
            A, B = bs.rank(RANK)
            if np.abs(B.T @ A - np.eye(RANK)).max() > 1e-6:
                raise SystemExit(f"cv3 block {b}: B^T A is not the identity")
            self.real[b] = (A, B)
            self.cents[b] = np.asarray(bs.C, dtype=np.float64)
            self.classes = list(bs.classes)
        self.rand = {
            b: (q, q)
            for b in BLOCKS
            for q in [
                subspace.random_basis(D, RANK, 1000 + b).astype(np.float64)
            ]
        }
        self.hooks = edit.install(tts, BLOCKS)
        self.recs = edit.install(tts, BLOCKS, cls=edit.MeanRecorder)

    def reads_as(self, means):
        """Per block, the class with the nearest centroid in the subspace."""
        import numpy as np

        out = {}
        for b, m in means.items():
            d = np.linalg.norm(
                (self.cents[b] - m[None, :]) @ self.real[b][1], axis=1
            )
            out[str(b)] = self.classes[int(np.argmin(d))]
        return out

    def centroid(self, b, lang):
        return self.cents[b][self.classes.index(label(lang))]

    def close(self):
        for h in list(self.hooks.values()) + list(self.recs.values()):
            h.close()


def render_chunked(tts, editor, e, arm, seed):
    """Generates one sentence under a chunked arm.

    Returns:
      ``(tokens, chunks)``: the chunk records carry the plan, token counts and,
      for a window target, what the target reads as.
    """
    from phonint_tts import generate

    s = ARMS[arm]
    chunks = plan(e, arm)
    _, feats = item_feats(e)
    bases = editor.rand if s.get("rand") else editor.real
    info = {}

    def edits(i):
        ch = chunks[i]
        if s["target"] == "alone":
            means, n_tok = generate.estimate(
                tts,
                editor.recs,
                feats[ch["wlo"] : ch["whi"]],
                est_seed(seed, i),
            )
            info[i] = {
                "est_tokens": n_tok,
                "reads_as": editor.reads_as(means),
            }
        elif s["target"] == "centroid":
            means = {b: editor.centroid(b, ch["lang"]) for b in BLOCKS}
        else:
            return None
        return {b: ("set", *bases[b], means[b]) for b in BLOCKS}

    tokens, per = generate.generate_chunked(
        tts,
        feats,
        [(c["lo"], c["hi"]) for c in chunks],
        seed,
        hooks=editor.hooks,
        edits=edits,
    )
    recs = []
    for i, (c, p) in enumerate(zip(chunks, per, strict=True)):
        recs.append(
            {
                **c,
                "pure": "+" not in c["wlang"],
                **{k: v for k, v in p.items() if k != "dose"},
                **info.get(i, {}),
            }
        )
    return tokens, recs
