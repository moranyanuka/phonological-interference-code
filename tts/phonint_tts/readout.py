"""The language probe at the TTS's speech-token rows.

The probe is fitted on monolingual probe utterances, each given to the model
as its IPA (``metadata/probe_text.jsonl.gz``) with its own speech tokens
teacher-forced. It is read on code-switched input in two sets, each
generated with seeds 0 to 3:

  switchlingua  each of the 288 sentences whole (``tog``) and each of its two
                language spans alone (``sep<i>``).
  spliced       every Spliced FLEURS input: a half alone (``sep__<half>``) and
                two halves in one input (``two__<h1>+<h2>``).

A generation of T tokens is read at its emit rows j = 1..T-1; row j stands for
the 40 ms of audio of token j, centred at (j + 0.5) / 25 s. The switch inside
a two-language generation is the forced aligner's cut on its audio, shipped
in ``metadata/cuts_<set>.json`` (None where the aligner found no single cut).
A row counts for a half when its centre lies inside the half with a margin
of 0.12 s at both ends; times and bounds are rounded to the microsecond.
"""

import functools
import gzip
import json

import numpy as np

from phonint import paths
from phonint.data import spliced_fleurs
from phonint_tts import paths as tpaths
from phonint_tts import switch

SECTION = "2_probe"
MODEL = "cv3"
LAYER = 7
SETS = ("switchlingua", "spliced")
SEEDS = (0, 1, 2, 3)
TOK_HZ = 25
MARGIN = 0.12
GRID = 6
META = tpaths.TTS_DIR / "experiments" / SECTION / "metadata"
CLASS = switch.LABEL


def probe_texts():
    """``{utt: IPA}`` the TTS is given for each probe utterance."""
    with gzip.open(META / "probe_text.jsonl.gz", "rt", encoding="utf-8") as f:
        return {r["utt"]: r["text"] for r in map(json.loads, f)}


def on_grid(x):
    return np.round(x, GRID)


def emit_times(n_tok):
    """Centres of the emit rows j = 1..n_tok-1, in seconds."""
    return on_grid((np.arange(1, n_tok) + 0.5) / TOK_HZ)


def inside(t, lo, hi):
    """Rows whose centre lies in ``[lo, hi)`` after the margin."""
    return (t >= on_grid(lo + MARGIN)) & (t < on_grid(hi - MARGIN))


def sl_name(key, cell, span, seed):
    span = "" if span is None else str(span)
    return f"{key}__{cell}{span}_s{seed}"


def sep_job(h):
    return f"sep__{h['key']}"


def two_job(h1, h2):
    return f"two__{h1['key']}+{h2['key']}"


def plan(set_name):
    """Every generation of a set, sorted by name."""
    out = []
    if set_name == "switchlingua":
        for key, e in sorted(switch.items().items()):
            for s in SEEDS:
                out.append(
                    {
                        "name": sl_name(key, "tog", None, s),
                        "key": key,
                        "cell": "tog",
                        "span": None,
                        "seed": s,
                    }
                )
                for i in range(len(e["spans"])):
                    out.append(
                        {
                            "name": sl_name(key, "sep", i, s),
                            "key": key,
                            "cell": "sep",
                            "span": i,
                            "seed": s,
                        }
                    )
    elif set_name == "spliced":
        jobs = set()
        for c in spliced_fleurs.clips().values():
            H = c["halves"]
            jobs |= {sep_job(H["a"]), sep_job(H["b"])}
            jobs |= {
                two_job(H["a"], H["b"]),
                two_job(H["a"], H["pa"]),
                two_job(H["pb"], H["b"]),
            }
        for j in sorted(jobs):
            for s in SEEDS:
                out.append({"name": f"{j}_s{s}", "job": j, "seed": s})
    else:
        raise ValueError(set_name)
    return sorted(out, key=lambda r: r["name"])


@functools.lru_cache(maxsize=1)
def _items():
    return switch.items()


@functools.lru_cache(maxsize=4)
def _sl_feats(key):
    return switch.item_feats(_items()[key])[1]


def job_feats(job):
    """Features of a spliced input, built word by word."""
    from phonint_tts import features

    hs = spliced_fleurs.halves()
    keys = job.split("__", 1)[1].split("+")
    rows = []
    for k in keys:
        for w in hs[k]["words"]:
            ph, f = features.ipa_to_features("".join(w["phones"]))
            if list(ph) != list(w["phones"]):
                raise SystemExit(f"{job}: {w['phones']} re-segments to {ph}")
            rows.append(np.asarray(f, dtype=np.float32))
    return np.concatenate(rows, 0)


def feats(rec):
    """(n, 24) input features of one generation."""
    if "job" in rec:
        return job_feats(rec["job"])
    f = _sl_feats(rec["key"])
    if rec["cell"] == "sep":
        lo, hi, _ = _items()[rec["key"]]["spans"][rec["span"]]
        f = f[lo:hi]
    return f


def _rows(d):
    return [
        r for f in sorted(d.glob("shard*.jsonl")) for r in paths.read_jsonl(f)
    ]


def read_tokens(set_name):
    """``{name: plan record with tokens}`` for every generation of a set.

    The generations are the TTS interference renders
    (``1_interference/01_render_switchlingua.py``, arms ``base`` and
    ``lmspan``, and ``05_render_spliced.py``).
    """
    got = {}
    if set_name == "switchlingua":
        for r in _rows(switch.arm_dir("base", make=False) / "tokens"):
            got[sl_name(r["key"], "tog", None, r["seed"])] = r["tokens"]
        for r in _rows(switch.arm_dir("lmspan", make=False) / "tokens"):
            for i, sp in enumerate(r["spans"]):
                got[sl_name(r["key"], "sep", i, r["seed"])] = sp["tokens"]
    else:
        for r in _rows(tpaths.work("spliced", "tokens", make=False)):
            got[f"{r['job']}_s{r['seed']}"] = r["tokens"]
    return {
        r["name"]: {**r, "tokens": got[r["name"]]}
        for r in plan(set_name)
        if r["name"] in got
    }


def read_dir(set_name, make=True):
    return tpaths.work(SECTION, f"reads_{set_name}", make=make)


def load_read(set_name, name, tokens):
    """Block 7 probabilities (T-1, 16) float32 of one generation."""
    z = np.load(read_dir(set_name, make=False) / f"{name}.npz")
    if z["tokens"].tolist() != list(tokens):
        raise SystemExit(f"{name}: read from other tokens than on record")
    return z["P"].astype(np.float32)


def cuts(set_name):
    """``{name: cut in seconds or None}`` for the two-language generations."""
    with open(META / f"cuts_{set_name}.json", encoding="utf-8") as f:
        return json.load(f)


def conversation(key):
    """The SwitchLingua conversation of a recording key."""
    return key.rsplit("_", 1)[0]


def own_prob(P, t, lo, hi, own):
    """Mean probability on class ``own`` over the rows inside ``[lo, hi)``."""
    m = inside(t, lo, hi)
    if not m.any():
        return None
    return float(P[m][:, own].mean())


def per_half(values, cells):
    """Averages each half's values over seeds.

    Args:
      values: ``[(half, cell, value)]`` in seed order; None values are
        skipped.
      cells: Every cell a half needs.

    Returns:
      ``{half: {cell: mean}}`` for the halves with a value in every cell.
    """
    by = {}
    for h, c, v in values:
        if v is not None:
            by.setdefault(h, {}).setdefault(c, []).append(v)
    return {
        h: {c: float(np.mean(bc[c])) for c in cells}
        for h, bc in by.items()
        if all(c in bc for c in cells)
    }
