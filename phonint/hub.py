"""Downloads the released probes, bases and datasets into ``$PI_DATA``."""

import os
import pathlib
import tarfile

from phonint import paths

REPOS = {
    "subspaces": ("phonological-interference-subspaces", "model", "release"),
    "spliced_fleurs": ("spliced-fleurs-cs", "dataset", "spliced_fleurs"),
    "decodes": ("phonological-interference-decodes", "dataset", "work"),
}


def namespace():
    return os.environ.get("PI_HF_NAMESPACE", "moranyanuka")


def fetch(name, revision=None, ignore=None):
    """Downloads and unpacks one released repository; returns its directory."""
    import huggingface_hub

    repo, kind, target = REPOS[name]
    out = pathlib.Path(
        huggingface_hub.snapshot_download(
            f"{namespace()}/{repo}",
            repo_type=kind,
            revision=revision,
            local_dir=paths.data(target, make=True),
            ignore_patterns=ignore,
        )
    )
    for archive in sorted(out.glob("*.tar")):
        with tarfile.open(archive) as t:
            t.extractall(out, filter="data")
        archive.unlink()
    return out
