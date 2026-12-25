"""Transcribes every Spliced FLEURS input: each half alone and each joined pair.

Usage:
  python experiments/1_interference/04_decode_spliced.py --model xeus

Models as in ``02_decode_switchlingua.py``. ``powsm_atttag`` decodes a half
alone and a same-language pair under that language's tag, and a two-language
pair once per tag, stored as ``{lang: phones}``. Writes
``work/interference/spliced/<model>/decodes.json`` with sections ``alone``
(half key) and ``whole`` (``<key>+<key>``); a failed decode is stored as null.
``--limit N`` decodes the inputs of N clips taken one per ordered pair in turn.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint.data import spliced_fleurs

MODELS = ("xeus", "powsm", "powsm_att", "powsm_atttag")


def transcriber(model, device):
    """Returns ``fn(wav, sr, lang)``."""
    if model == "xeus":
        from phonint.models import xeus

        m = xeus.load(device)
        return lambda y, sr, lang=None: xeus.transcribe(m, y, sr)
    from phonint.models import powsm

    dec = {"powsm": "ctc", "powsm_att": "att", "powsm_atttag": "att_tag"}[model]
    t = powsm.Transcriber(dec, device=device)
    if dec == "att_tag":
        return lambda y, sr, lang: t(y, sr, tag=powsm.TAGS[lang])
    return lambda y, sr, lang=None: t(y, sr)


def safe(fn, *args):
    try:
        return fn(*args)
    except Exception as ex:  # noqa: BLE001
        print(f"  decode failed: {type(ex).__name__}: {ex}", flush=True)
        return None


def spread(cs, n):
    """Returns the first ``n`` clips taken round-robin over ordered pairs."""
    order = sorted(cs, key=lambda u: (u.rsplit("__", 1)[1], u))
    return {u: cs[u] for u in order[: n or None]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    f = paths.work("interference", "spliced", a.model) / "decodes.json"
    out = paths.read_json(f) if f.exists() else {"alone": {}, "whole": {}}
    jobs = spliced_fleurs.decode_jobs(spread(spliced_fleurs.clips(), a.limit))
    todo = [(s, k, hs) for s, k, hs in jobs if k not in out[s]]
    print(f"{a.model}: {len(todo)} of {len(jobs)} inputs to decode", flush=True)
    if not todo:
        return
    fn = transcriber(a.model, a.device)
    sr = spliced_fleurs.SR
    for n, (s, k, hs) in enumerate(todo, 1):
        y, _ = spliced_fleurs.input_audio(hs)
        langs = sorted({h["lang"] for h in hs})
        if a.model != "powsm_atttag":
            out[s][k] = safe(fn, y, sr)
        elif len(langs) == 1:
            out[s][k] = safe(fn, y, sr, langs[0])
        else:
            out[s][k] = {lg: safe(fn, y, sr, lg) for lg in langs}
        if n % 50 == 0 or n == len(todo):
            paths.write_json(f, out)
            print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
