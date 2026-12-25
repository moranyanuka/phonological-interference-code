"""Cuts two-half Spliced FLEURS generations; transcribes every half (GPU).

Usage:
  CUDA_VISIBLE_DEVICES=0 python \
      tts/experiments/1_interference/07_transcribe_spliced.py

A half generated alone is transcribed whole. A two-half generation is cut at
its alignment's cut (``06_align``), ``y[:c]`` and ``y[c:]`` with
``c = round(cut * sr)`` at the file's own rate, each piece written as 16-bit
audio to ``work/tts/spliced/cut/`` and transcribed alone; one whose
alignment failed is not transcribed. PhoneticXeus via
`phonint.models.xeus.transcribe`, no language tag. Resumable:
``work/tts/spliced/transcripts.jsonl`` gets ``{name, phones}`` with ``name``
``<job>_s<seed>`` or ``<job>_s<seed>__<0|1>``; ``phones`` is None when the
call failed.
"""

import argparse
import importlib.util
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import paths as tpaths

from phonint import audio
from phonint import paths

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = (0, 1, 2, 3)


def jobs():
    spec = importlib.util.spec_from_file_location(
        "render_spliced", HERE / "05_render_spliced.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.jobs()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", default=None, help="restrict to these jobs")
    a = ap.parse_args()

    w = tpaths.work("spliced")
    rdir, cdir = w / "renders", w / "cut"
    cuts = {}
    for f in sorted(w.glob("align_*.jsonl")):
        for r in paths.read_jsonl(f):
            if r["render"] in cuts:
                raise SystemExit(f"{r['render']} is aligned twice")
            cuts[r["render"]] = r
    js = jobs()
    if a.jobs:
        want = set(a.jobs.split(","))
        js = [j for j in js if j["job"] in want]
    out_p = w / "transcripts.jsonl"
    done = set()
    if out_p.exists():
        done = {r["name"] for r in paths.read_jsonl(out_p)}
    todo = []
    for j in js:
        for s in SEEDS:
            key = f"{j['job']}_s{s}"
            src = rdir / f"{key}.wav"
            if not src.exists():
                continue
            if j["job"].startswith("sep__"):
                if key not in done:
                    todo.append((key, src, None))
                continue
            rec = cuts.get(key)
            if rec is None or not rec["ok"]:
                continue
            for i in (0, 1):
                if f"{key}__{i}" not in done:
                    todo.append((f"{key}__{i}", src, (rec["cut"], i)))
    print(f"{len(todo)} files to transcribe", flush=True)
    if not todo:
        return

    from phonint.models import xeus

    m = xeus.load()
    cdir.mkdir(parents=True, exist_ok=True)
    with open(out_p, "a", encoding="utf-8") as fh:
        for n, (name, src, piece) in enumerate(todo, 1):
            y, sr = audio.load(src)
            if piece is not None:
                c = int(round(piece[0] * sr))
                y = y[:c] if piece[1] == 0 else y[c:]
                p = cdir / f"{name}.wav"
                audio.write_wav(p, y, sr)
                y, sr = audio.load(p)
            try:
                ph = xeus.transcribe(m, y, sr)
            except RuntimeError as e:
                print(f"  {name}: {e}", flush=True)
                ph = None
            fh.write(
                json.dumps({"name": name, "phones": ph}, ensure_ascii=False)
                + "\n"
            )
            if n % 200 == 0 or n == len(todo):
                fh.flush()
                print(f"  {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
