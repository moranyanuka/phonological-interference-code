"""One data root, ``$PI_DATA``, for everything downloaded or written."""

import json
import os
import pathlib

ENV = "PI_DATA"
REPO = pathlib.Path(__file__).resolve().parents[1]
METADATA = REPO / "metadata"


def root():
    """Returns the data root."""
    v = os.environ.get(ENV)
    if not v:
        raise SystemExit(f"Set {ENV} to the data directory (see README).")
    return pathlib.Path(v).expanduser()


def data(*parts, make=False):
    """Returns ``$PI_DATA/<parts>``, created as a directory if ``make``."""
    p = root().joinpath(*parts)
    if make:
        p.mkdir(parents=True, exist_ok=True)
    return p


def work(section, *parts, make=True):
    """Returns ``$PI_DATA/work/<section>/<parts>`` for intermediates."""
    p = data("work", section, *parts)
    if make:
        (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
    return p


def results(section):
    """Returns the tracked results directory of ``experiments/<section>``."""
    p = REPO / "experiments" / section / "results"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _replace(path, write):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        write(f)
    os.replace(tmp, path)
    return path


def write_json(path, obj):
    return _replace(
        path, lambda f: json.dump(obj, f, ensure_ascii=False, indent=1)
    )


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path, rows):
    def write(f):
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return _replace(path, write)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
