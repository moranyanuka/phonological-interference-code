"""Fetches the probe's IPAPack++ utterances.

Usage:
  python scripts/fetch_ipapack.py [--only FILE ...] [--keep] [--check-remote]

Downloads each IPAPack++ train shard and FLEURS-IPA test tar listed in
``metadata/ipapack_sources.json`` (pinned revisions), extracts only the
utterances in ``metadata/ipapack_manifest.jsonl.gz``, scales each to -23 dBFS
rms (gain capped so the peak stays at 0.99; FLEURS test is rounded to 16 bits
first, as IPAPack++ stores FLEURS train) and writes 16 kHz PCM16 flac to
``$PI_DATA/ipapack/audio/<lang>/<utt>.flac``. Every written clip is checked
against the manifest's ``pcm_sha256``. A tar is deleted once extracted unless
``--keep``. The 53 listed archives total about 116 GB; at most ``--workers``
tars are on disk at once.

``--check-remote`` only checks that every listed file resolves on the Hub.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import io
import os
import pathlib
import sys
import tarfile
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from phonint import paths
from phonint.data import ipapack

TARGET_DBFS = -23.0
PEAK_CAP = 0.99


def level(x, quantize=False):
    """Returns ``x`` scaled to TARGET_DBFS rms, the gain capped at PEAK_CAP."""
    x = np.asarray(x, dtype=np.float32)
    if quantize:
        x = (np.round(x.astype(np.float64) * 32768.0) / 32768.0).astype(
            np.float32
        )
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    g = 10 ** (TARGET_DBFS / 20) / rms
    if g * peak > PEAK_CAP:
        g = PEAK_CAP / peak
    return (x * g).astype(np.float32), float(20 * np.log10(g))


def pcm_sha(path):
    import soundfile as sf

    y, _ = sf.read(str(path), dtype="int16")
    return hashlib.sha256(y.astype("<i2").tobytes()).hexdigest()[:16]


def decode(member, data):
    import soundfile as sf

    if member.endswith(".npy"):
        return np.load(io.BytesIO(data)), True
    y, sr = sf.read(io.BytesIO(data), dtype="float32")
    if sr != ipapack.SR or y.ndim != 1:
        raise ValueError(f"{member}: {sr} Hz, shape {y.shape}")
    return y, False


def extract(tar_path, want):
    """Writes the wanted members of one tar; returns the rows not found."""
    import soundfile as sf

    left = dict(want)
    with tarfile.open(tar_path) as tf:
        for m in tf:
            row = left.pop(m.name, None)
            if row is None:
                continue
            x, quantize = decode(m.name, tf.extractfile(m).read())
            y, gain = level(x, quantize)
            if abs(gain - row["gain_db"]) > 1e-6:
                raise ValueError(
                    f"{row['utt']}: gain {gain} != {row['gain_db']}"
                )
            dst = ipapack.audio_path(row)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f"{dst.stem}.part.flac")
            sf.write(str(tmp), y, ipapack.SR, format="FLAC", subtype="PCM_16")
            if pcm_sha(tmp) != row["pcm_sha256"]:
                raise ValueError(
                    f"{row['utt']}: audio differs from the manifest"
                )
            os.replace(tmp, dst)
            if not left:
                break
    return sorted(r["utt"] for r in left.values())


def fetch(src, want, revisions, keep):
    import huggingface_hub

    repo, fname = src.rsplit("/", 1)
    raw = paths.data("ipapack", "raw", repo.replace("/", "__"), make=True)
    for attempt in range(5):
        try:
            p = huggingface_hub.hf_hub_download(
                repo,
                fname,
                repo_type="dataset",
                revision=revisions[repo],
                local_dir=str(raw),
            )
            break
        except Exception:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(30 * (attempt + 1))
    missing = extract(p, want)
    if not keep:
        os.remove(p)
    return src, len(want), missing


def check_remote(src_files, revisions):
    import huggingface_hub

    api = huggingface_hub.HfApi()
    bad = []
    for repo, files in src_files.items():
        got = {
            x.path: x
            for x in api.get_paths_info(
                repo, files, revision=revisions[repo], repo_type="dataset"
            )
        }
        bad += [f"{repo}/{f}" for f in files if f not in got]
        size = sum(getattr(got[f], "size", 0) or 0 for f in files if f in got)
        print(
            f"{repo}@{revisions[repo][:8]}: {len(got)}/{len(files)} files, "
            f"{size / 1e9:.1f} GB"
        )
    if bad:
        raise SystemExit(f"{len(bad)} files do not resolve: {bad[:5]}")
    print("all listed files resolve")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", help="repo/file sources to fetch")
    ap.add_argument("--keep", action="store_true", help="keep downloaded tars")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--check-remote", action="store_true")
    a = ap.parse_args()

    src = ipapack.sources()
    if a.check_remote:
        check_remote(src["files"], src["revisions"])
        return
    by_src = collections.defaultdict(dict)
    for r in ipapack.manifest():
        if not ipapack.audio_path(r).exists():
            by_src[r["src"]][r["member"]] = r
    todo = sorted(by_src)
    if a.only:
        unknown = set(a.only) - {r["src"] for r in ipapack.manifest()}
        if unknown:
            raise SystemExit(f"Not in the manifest: {sorted(unknown)}")
        todo = [s for s in todo if s in a.only]
    print(
        f"{len(todo)} files to fetch, "
        f"{sum(len(by_src[s]) for s in todo)} utterances"
    )
    with concurrent.futures.ThreadPoolExecutor(a.workers) as ex:
        jobs = [
            ex.submit(fetch, s, by_src[s], src["revisions"], a.keep)
            for s in todo
        ]
        bad = []
        for j in concurrent.futures.as_completed(jobs):
            s, n, missing = j.result()
            bad += missing
            print(f"  {s}: {n - len(missing)}/{n} written", flush=True)
    if bad:
        raise SystemExit(f"{len(bad)} utterances missing from their tars")


if __name__ == "__main__":
    main()
