"""Transcribes every SwitchLingua span alone (SEP) and every recording (TOG).

Usage:
  python experiments/1_interference/02_decode_switchlingua.py --model xeus

Models: ``xeus``; ``powsm`` (CTC head); ``powsm_att`` (attention decoder,
``<unk>``); ``powsm_atttag`` (attention decoder under each span's own language
tag, the whole recording decoded once per tag). Writes
``work/interference/switchlingua/<model>/{spans,whole}.jsonl``; a failed decode
is stored as null. PhoneticXeus reads whole recordings from the 16-bit decode,
POWSM from the float decode.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import audio
from phonint import paths
from phonint.data import switchlingua

MODELS = ("xeus", "powsm", "powsm_att", "powsm_atttag")


def transcriber(model, device):
    """Returns ``fn(wav, sr, lang)`` and whether to decode to 16-bit PCM."""
    if model == "xeus":
        from phonint.models import xeus

        m = xeus.load(device)
        return (lambda y, sr, lang=None: xeus.transcribe(m, y, sr)), True
    from phonint.models import powsm

    dec = {"powsm": "ctc", "powsm_att": "att", "powsm_atttag": "att_tag"}[model]
    t = powsm.Transcriber(dec, device=device)
    if dec == "att_tag":
        return (lambda y, sr, lang: t(y, sr, tag=powsm.TAGS[lang])), False
    return (lambda y, sr, lang=None: t(y, sr)), False


def safe(fn, *args):
    try:
        return fn(*args)
    except Exception as ex:  # noqa: BLE001
        print(f"  decode failed: {type(ex).__name__}: {ex}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    d = paths.work("interference", "switchlingua", a.model)
    done = {}
    for name in ("spans", "whole"):
        f = d / f"{name}.jsonl"
        done[name] = (
            {r["key"]: r for r in paths.read_jsonl(f)} if f.exists() else {}
        )
    its = switchlingua.items()
    keys = sorted(its)[: a.limit or None]
    todo = [k for k in keys if k not in done["spans"] or k not in done["whole"]]
    print(f"{a.model}: {len(todo)} of {len(keys)} to decode", flush=True)
    if not todo:
        return
    fn, pcm16 = transcriber(a.model, a.device)
    for n, k in enumerate(todo, 1):
        e = its[k]
        spans = []
        for i, (_, _, lang) in enumerate(e["runs"]):
            y, sr = audio.load(switchlingua.span_audio_path(k, i))
            spans.append({"lang": lang, "phones": safe(fn, y, sr, lang)})
        done["spans"][k] = {"key": k, "spans": spans}
        y, sr = audio.load(switchlingua.source_path(e), pcm16=pcm16)
        if a.model == "powsm_atttag":
            langs = sorted({r[2] for r in e["runs"]})
            whole = {"by_lang": {lg: safe(fn, y, sr, lg) for lg in langs}}
        else:
            whole = {"phones": safe(fn, y, sr)}
        done["whole"][k] = {"key": k, **whole}
        if n % 20 == 0 or n == len(todo):
            for name in ("spans", "whole"):
                paths.write_jsonl(
                    d / f"{name}.jsonl",
                    [done[name][x] for x in sorted(done[name])],
                )
            print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
