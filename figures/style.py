"""Shared colours and axis styling for the paper figures."""

import pathlib

MARK = "#e34948"
REST = "#898781"
INK = "#0b0b0b"
SECOND = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURF = "#ffffff"

REPO = pathlib.Path(__file__).resolve().parents[1]
OUT = REPO / "figures" / "out"


def results(*parts):
    return REPO.joinpath(*parts)


def clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURF)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(OUT / f"{name}.{ext}", facecolor=SURF, **kw)
    print(f"-> {OUT / name}.pdf")
