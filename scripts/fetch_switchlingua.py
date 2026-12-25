"""Downloads the 288 SwitchLingua recordings the paper uses.

SwitchLingua's audio is CC-BY-NC-4.0 and gated: accept its terms at
https://huggingface.co/datasets/Shelton1013/SwitchLingua_audio and log in
(``hf auth login``) first. Files go to ``$PI_DATA/switchlingua/source`` at the
pinned revision and are checked against the hashes in the metadata.

Usage:
  python scripts/fetch_switchlingua.py
"""

import hashlib
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import huggingface_hub

from phonint import paths


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    meta = paths.read_json(paths.METADATA / "switchlingua_v2.json")
    src = meta["source"]
    root = paths.data("switchlingua", "source", make=True)
    files = sorted(
        {e["audio"]: e["sha256"] for e in meta["items"].values()}.items()
    )
    bad = []
    for i, (rel, want) in enumerate(files, 1):
        dst = root / rel
        if not (dst.exists() and sha256(dst) == want):
            got = huggingface_hub.hf_hub_download(
                src["hf_dataset"],
                rel,
                repo_type="dataset",
                revision=src["revision"],
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(got, dst)
        if sha256(dst) != want:
            bad.append(rel)
        if i % 50 == 0 or i == len(files):
            print(f"  {i}/{len(files)}", flush=True)
    if bad:
        raise SystemExit(
            f"{len(bad)} files differ from the recorded hashes: {bad}"
        )
    print(f"{len(files)} recordings in {root}, all hashes match")


if __name__ == "__main__":
    main()
