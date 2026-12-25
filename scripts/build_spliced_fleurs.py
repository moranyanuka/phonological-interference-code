"""Builds the Spliced FLEURS audio from the FLEURS test split.

Usage:
  python scripts/build_spliced_fleurs.py [--workers 6]

Downloads ``data/<lang>/audio/test.tar.gz`` of ``google/fleurs`` (CC-BY-4.0)
at the pinned revision for the six languages, and writes every utterance the
clips use to ``$PI_DATA/spliced_fleurs/audio/<lang>/<utt>.flac``: rounded to
16 bits, scaled to -23 dBFS RMS (less if a peak would pass 0.99), stored as
16-bit FLAC. The cut table in ``metadata/spliced_fleurs.json`` gives each
half's sample range and IPA, so no aligner or phonemizer runs here. Every
utterance and every faded half is checked against its stored hash.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import io
import multiprocessing
import os
import pathlib
import sys
import tarfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from phonint import paths
from phonint.data import spliced_fleurs


def level(x, target_dbfs, peak_cap):
    """Rounds to the 16-bit grid, then scales to ``target_dbfs`` RMS."""
    x = np.asarray(x, dtype=np.float32)
    x = (np.round(x.astype(np.float64) * 32768.0) / 32768.0).astype(np.float32)
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    g = 10 ** (target_dbfs / 20) / rms
    if g * peak > peak_cap:
        g = peak_cap / peak
    return (x * g).astype(np.float32)


def pcm_sha256(path):
    import soundfile as sf

    y, _ = sf.read(path, dtype="int16")
    return hashlib.sha256(y.astype("<i2").tobytes()).hexdigest()


def build_language(fleurs, want):
    """Writes the wanted utterances of one FLEURS language.

    Args:
      fleurs: FLEURS language directory, e.g. ``en_us``.
      want: ``{file name: (utt, sha256)}``.

    Returns:
      ``(fleurs, written, already present, missing file names)``.
    """
    import huggingface_hub
    import soundfile as sf

    m = spliced_fleurs.meta()
    todo = {}
    kept = 0
    for name, (utt, sha) in want.items():
        p = spliced_fleurs.audio_path(utt)
        if p.exists() and pcm_sha256(p) == sha:
            kept += 1
        else:
            todo[name] = (utt, sha, p)
    if not todo:
        return fleurs, 0, kept, []
    tar = huggingface_hub.hf_hub_download(
        m["source"]["hf_dataset"],
        f"data/{fleurs}/audio/test.tar.gz",
        repo_type="dataset",
        revision=m["source"]["revision"],
    )
    n = 0
    with tarfile.open(tar, "r|gz") as tf:
        for mem in tf:
            name = os.path.basename(mem.name)
            if not mem.isfile() or name not in todo:
                continue
            utt, sha, p = todo.pop(name)
            y, sr = sf.read(
                io.BytesIO(tf.extractfile(mem).read()), dtype="float32"
            )
            if sr != spliced_fleurs.SR or y.ndim != 1:
                raise SystemExit(f"{name}: {y.shape} at {sr} Hz")
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{p.stem}.part.flac")
            sf.write(
                str(tmp),
                level(y, m["target_dbfs"], m["peak_cap"]),
                sr,
                format="FLAC",
                subtype="PCM_16",
            )
            if pcm_sha256(tmp) != sha:
                tmp.unlink()
                raise SystemExit(
                    f"{fleurs}/{name}: audio differs from the cut table"
                )
            os.replace(tmp, p)
            n += 1
    return fleurs, n, kept, sorted(todo)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    t0 = time.time()
    paths.data("spliced_fleurs", "audio", make=True)
    by = collections.defaultdict(dict)
    for utt, u in spliced_fleurs.meta()["utterances"].items():
        by[u["fleurs"]][u["file"]] = (utt, u["sha256"])
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(a.workers, len(by)),
        mp_context=multiprocessing.get_context("spawn"),
    ) as ex:
        res = list(
            ex.map(build_language, sorted(by), [by[k] for k in sorted(by)])
        )
    missing = []
    for fleurs, n, kept, miss in res:
        print(f"{fleurs}: {n} written, {kept} present, {len(miss)} missing")
        missing += [f"{fleurs}/{x}" for x in miss]
    if missing:
        raise SystemExit(f"not in the FLEURS test archives: {missing[:5]}")

    hs = spliced_fleurs.halves()
    bad = [
        k
        for k, h in hs.items()
        if hashlib.sha256(
            spliced_fleurs.half_audio(h).astype("<f4").tobytes()
        ).hexdigest()
        != h["sha256"]
    ]
    if bad:
        raise SystemExit(
            f"{len(bad)} halves differ from the cut table: {bad[:3]}"
        )
    n_utt = sum(len(v) for v in by.values())
    print(
        f"{n_utt} utterances and {len(hs)} halves match the cut table "
        f"({time.time() - t0:.0f} s)"
    )


if __name__ == "__main__":
    main()
