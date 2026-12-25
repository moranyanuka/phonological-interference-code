"""Repository hygiene: no local paths or secrets; a self-contained core."""

import ast
import pathlib
import re
import subprocess

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
TEXT = {
    ".py",
    ".md",
    ".txt",
    ".toml",
    ".json",
    ".jsonl",
    ".sh",
    ".cfg",
    ".yaml",
    ".lock",
}
SKIP = {".git", "__pycache__", ".ruff_cache", ".pytest_cache"}

FORBIDDEN = {
    "absolute path": r"(?<![\w.])/(?:home|Users|mnt|scratch|data\d*)/",
    "email": r"[\w.+-]+@[\w-]+\.(?:ac|edu|com|org|net)\b",
    "token": r"\bhf_[A-Za-z0-9]{30,}\b",
}


def _files():
    """Yields the text files git would commit (tracked or not ignored)."""
    out = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    for name in sorted(filter(None, out)):
        p = REPO / name
        if p.suffix in TEXT and p.is_file() and not SKIP & set(p.parts):
            if p.name == "test_hygiene.py":
                continue
            yield p


@pytest.mark.parametrize("name,pattern", sorted(FORBIDDEN.items()))
def test_forbidden_text(name, pattern):
    rx = re.compile(pattern)
    hits = []
    for p in _files():
        for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if rx.search(line):
                hits.append(f"{p.relative_to(REPO)}:{i}: {line.strip()[:100]}")
    assert not hits, "\n".join(hits[:20])


def _imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif (
            isinstance(node, ast.ImportFrom) and node.module and not node.level
        ):
            yield node.module


def test_core_never_imports_tts():
    bad = [
        f"{p.relative_to(REPO)}: {m}"
        for d in ("phonint", "experiments", "scripts", "figures", "examples")
        for p in _files()
        if p.suffix == ".py" and p.relative_to(REPO).parts[0] == d
        for m in _imports(p)
        if m.split(".")[0] in {"tts", "cosyvoice", "matcha"}
    ]
    assert not bad, "\n".join(bad)
