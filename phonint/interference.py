"""From span transcripts to the paired interference Δ.

A recording holds two languages and is processed in conditions: SEP (each span
transcribed alone), TOG (the whole recording, each span read off its alignment)
and, on the spliced set, SAME (each span spliced to another speaker of its own
language). Repeated decodes of a condition are averaged within the recording.

Per recording and condition, ``r_min`` is the lower of the two languages'
recalls. Across recordings, ``Δ = mean(r_min(SEP) − r_min(TOG))`` with a
recording-bootstrap interval, and the relative drop is the ratio of means
``Σ Δ / Σ r_min(SEP)``.
"""

import collections

from phonint import recall
from phonint import stats

READINGS = ("lenient", "strict")


def recording_tiers(spans, spec):
    """Tier counts per language for one decode of one recording.

    Args:
      spans: ``[(lang, gold, hyp)]``; a None ``hyp`` makes the decode
        unmeasurable.
      spec: One pair's entry of `recall.unshared_sets`.

    Returns:
      ``{lang: {"tiers", "ins", "n_gold"} or None}``, or None.
    """
    if any(h is None for _, _, h in spans):
        return None
    langs = list(spec["unshared"])
    out = dict.fromkeys(langs)
    for lang, gold, hyp in spans:
        if not gold:
            continue
        p = langs[1] if lang == langs[0] else langs[0]
        c, ins, n = recall.span_tiers(
            tuple(gold),
            tuple(hyp),
            spec["unshared"][lang],
            spec["inventory"][p],
            spec["unshared"][p],
        )
        acc = out[lang] or {
            "tiers": recall.empty_tiers(),
            "ins": 0,
            "n_gold": 0,
        }
        recall.add_tiers(acc["tiers"], c)
        acc["ins"] += ins
        acc["n_gold"] += n
        out[lang] = acc
    return out


def _avg(xs):
    return stats.seqsum(xs) / len(xs) if xs else None


def _rmin(d):
    return None if any(v is None for v in d.values()) else min(d.values())


def cell(reps, langs):
    """Summarizes one recording in one condition from its repeated decodes."""
    reps = [r for r in reps if r is not None]
    if not reps:
        return None
    rec = {rd: {lang: [] for lang in langs} for rd in READINGS}
    sh = {lang: [] for lang in langs}
    outc = collections.defaultdict(list)
    for r in reps:
        o = collections.Counter()
        for lang in langs:
            t = r.get(lang)
            if t is None:
                continue
            for rd in READINGS:
                v = recall.unshared_recall(t["tiers"], rd)
                if v is not None:
                    rec[rd][lang].append(v[0] / v[1])
            v = recall.shared_recall(t["tiers"])
            if v is not None:
                sh[lang].append(v[0] / v[1])
            m = t["tiers"]["unshared"]
            if m["tot"]:
                o.update({k: m[k] for k in recall.OUTCOMES + ("tot",)})
        if o["tot"]:
            for k in recall.OUTCOMES:
                outc[k].append(o[k] / o["tot"])
    c = {
        "n": len(reps),
        "recall": {
            rd: {lang: _avg(rec[rd][lang]) for lang in langs} for rd in READINGS
        },
        "recall_shared": {lang: _avg(sh[lang]) for lang in langs},
        "outcomes": {k: _avg(outc[k]) for k in recall.OUTCOMES},
    }
    for rd in READINGS:
        c[rd] = _rmin(c["recall"][rd])
    c["shared"] = _rmin(c["recall_shared"])
    return c


def scored(cells, key):
    """Returns sorted ``[(recording, value)]`` where ``key`` is defined."""
    return [
        (k, c[key])
        for k, c in sorted(cells.items())
        if c is not None and c.get(key) is not None
    ]


def _defined(c, key):
    return c is not None and c.get(key) is not None


def drop(a, b, key, keys=None):
    """Returns sorted ``[(recording, a − b)]`` over shared recordings."""
    if keys is None:
        keys = [
            k
            for k in set(a) & set(b)
            if _defined(a[k], key) and _defined(b[k], key)
        ]
    return [(k, a[k][key] - b[k][key]) for k in sorted(keys)]


def drop_rel(a, b, key, keys=None):
    return [(k, d, a[k][key]) for k, d in drop(a, b, key, keys)]


def control_keys(*conds):
    """Recordings with both a strict and a shared r_min in every condition."""
    ks = set.intersection(*(set(c) for c in conds))
    return sorted(
        k
        for k in ks
        if all(
            _defined(c[k], "strict") and _defined(c[k], "shared") for c in conds
        )
    )


def compare(sep, tog):
    """Δ from ``sep`` to ``tog`` (dicts recording -> `cell`)."""
    ctl = control_keys(sep, tog)
    return {
        "lenient": stats.boot(drop(sep, tog, "lenient")),
        "lenient_rel": stats.boot_rel(drop_rel(sep, tog, "lenient")),
        "strict": stats.boot(drop(sep, tog, "strict")),
        "shared": stats.boot(drop(sep, tog, "shared", ctl)),
        "shared_rel": stats.boot_rel(drop_rel(sep, tog, "shared", ctl)),
    }


def levels(cells, keys=None, shared_keys=None):
    """Mean r_min of one condition, with intervals, and the outcome shares."""
    sub = cells if keys is None else {k: cells[k] for k in keys}
    shs = cells if shared_keys is None else {k: cells[k] for k in shared_keys}
    live = [c for _, c in sorted(sub.items()) if c is not None]
    return {
        "lenient": stats.boot(scored(sub, "lenient")),
        "strict": stats.boot(scored(sub, "strict")),
        "shared": stats.boot(scored(shs, "shared")),
        "outcomes": {
            k: stats.mean([c["outcomes"][k] for c in live])
            for k in recall.OUTCOMES
        },
        "n": len(live),
    }
