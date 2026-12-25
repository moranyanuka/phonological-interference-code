"""Figure fig:sweeps: the subspace edit against start block, rank and probe.

One row per recognizer, three panels:

* start block: loss of A's unshared phonemes (Δ, lenient) with the rank-15
  subspace set to B's centroid, on the development speakers; solid edits
  every block from the start up, dashed the start block alone.
* rank: Δ against rank k at the selected start block, on the test speakers,
  with the pair direction (rank 1, diamond) and the random shift (cross).
* decodability: probe score on the true language inside the rank-k subspace
  at the selected start block, chance dotted.

Blue is the unwhitened construction, orange the whitened one. Dotted squares
are the shared phonemes of the same utterances. A hollow marker is an edit
outside the degradation gate.

Usage:
  python figures/fig_sweeps.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
from matplotlib import lines
from matplotlib import pyplot as plt
from matplotlib import ticker
import style

MODELS = [("powsm", "POWSM", 9), ("xeus", "PhoneticXeus", 19)]
CONSTRUCTIONS = ("raw", "whitened")
K_MAX = 15
COLOR = {"raw": "#2a78d6", "whitened": "#eb6834"}
INK = "#1f1f1e"
MUTED = "#6b6a64"
GRID = "#e6e5e0"


def _read(name):
    p = style.results("experiments", "3_subspace", "results", name)
    return json.loads(p.read_text(encoding="utf-8"))


def parse(tag):
    """Returns ``{kind, cons, start, k, span, target}`` of an arm tag."""
    p = tag.split(":")
    out = {"kind": p[0], "cons": p[1], "start": int(p[2][1:])}
    rest = p[3:]
    if rest and rest[0].startswith("k"):
        out["k"] = int(rest[0][1:])
        rest = rest[1:]
    out["span"] = rest[0]
    out["target"] = rest[1] if len(rest) > 1 else None
    return out


def _point(arm, tier):
    d = arm["delta"][tier]
    return d["value"], d["ci"], arm["gate"]["in_range"]


def load(model):
    """Returns the drawn points of one recognizer.

    ``layer[cons][span]`` and ``layer_shared[cons]``: (start, Δ, ci, in gate);
    ``rank[cons]``, ``rank_shared[cons]``: (k, Δ, ci, in gate); ``pair[cons]``
    and ``rand[cons]``: (k, Δ, ci, in gate) or None; ``decode[cons]``: (k,
    score) pairs; ``chance``.
    """
    sel_res = _read(f"steer_{model}_select.json")
    sel, larms = sel_res["selection"], sel_res["arms"]
    arms = _read(f"steer_{model}_report.json")["arms"]
    dec = _read(f"decodability_{model}.json")
    by_block = {r["layer"]: r["decode"] for r in dec["per_block"]}
    out = {
        "layer": {},
        "layer_shared": {},
        "rank": {},
        "rank_shared": {},
        "pair": {},
        "rand": {},
        "decode": {},
        "chance": dec["chance"],
    }
    for cons in CONSTRUCTIONS:
        out["layer"][cons] = {}
        for span in ("cum", "one"):
            out["layer"][cons][span] = sorted(
                (parse(t)["start"], *_point(s, "lenient"))
                for t, s in larms.items()
                if t.startswith(f"set:{cons}:")
                and t.endswith(f":k{K_MAX}:{span}:B")
            )
        out["layer_shared"][cons] = sorted(
            (parse(t)["start"], *_point(s, "unmarked"))
            for t, s in larms.items()
            if t.startswith(f"set:{cons}:")
            and t.endswith(f":k{K_MAX}:cum:B")
            and "unmarked" in s.get("delta", {})
        )
        start = sel[cons]["start_star"]
        head = f"set:{cons}:L{start}:"
        out["rank"][cons] = sorted(
            (parse(t)["k"], *_point(s, "lenient"))
            for t, s in arms.items()
            if t.startswith(head) and t.endswith(":cum:B")
        )
        out["rank_shared"][cons] = sorted(
            (parse(t)["k"], *_point(s, "unmarked"))
            for t, s in arms.items()
            if t.startswith(head)
            and t.endswith(":cum:B")
            and "unmarked" in s.get("delta", {})
        )
        pair = arms.get(f"pair:{cons}:L{start}:cum:B")
        out["pair"][cons] = (
            (1, *_point(pair, "lenient")) if pair and "delta" in pair else None
        )
        out["rand"][cons] = [
            (parse(t)["k"], *_point(s, "lenient"))
            for t, s in arms.items()
            if t.startswith(f"rand:{cons}:L{start}:") and t.endswith(":cum:s1")
        ]
        dd = by_block[start][cons]
        ks = sorted(int(k) for k in dd)
        out["decode"][cons] = [(k, dd[str(k)]["prob"]) for k in ks]
    return out


def _errbar(ax, x, ci, color, lw=1, alpha=0.5):
    ax.plot([x, x], ci, color=color, lw=lw, alpha=alpha)


def _shared(ax, pts, color, line=True):
    if line and len(pts) >= 2:
        ax.plot(
            [p[0] for p in pts], [p[1] for p in pts], ":", color=color, lw=1.4
        )
    for x, y, ci, ok in pts:
        _errbar(ax, x, ci, color, lw=0.8, alpha=0.4)
        ax.plot(
            x,
            y,
            "s",
            ms=3.2,
            color=color,
            mfc=color if ok else "white",
            mew=0.9,
        )


def _marker(ax, x, y, ci, ok, color, shape="o", ms=5, label=None):
    _errbar(ax, x, ci, color)
    ax.plot(
        x,
        y,
        shape,
        ms=ms,
        color=color,
        mfc=color if ok else "white",
        mew=1.2,
        label=label,
    )


def _finish(ax, xlabel, title, first):
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    if first:
        ax.set_title(title, color=INK, loc="left")


def draw_layer(ax, pts, name, n_blocks, first):
    for cons in CONSTRUCTIONS:
        for span, ls in (("cum", "-"), ("one", "--")):
            pp = pts["layer"][cons][span]
            ax.plot(
                [p[0] for p in pp],
                [p[1] for p in pp],
                ls,
                color=COLOR[cons],
                lw=2,
            )
            for x, y, ci, ok in pp:
                _marker(ax, x, y, ci, ok, COLOR[cons])
        _shared(ax, pts["layer_shared"][cons], COLOR[cons])
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel(f"{name}\nloss of A's phones (Δ)")
    ax.set_xlim(-0.5, n_blocks - 0.5)
    _finish(ax, "start block", "layer sweep, k = 15 (select tier)", first)


def draw_rank(ax, pts, first):
    for cons in CONSTRUCTIONS:
        pp = pts["rank"][cons]
        if len(pp) < 2:
            continue
        sweep = len(pp) >= 3
        if sweep:
            ax.plot(
                [p[0] for p in pp],
                [p[1] for p in pp],
                "-",
                color=COLOR[cons],
                lw=2,
            )
        for k, y, ci, ok in pp:
            _marker(ax, k, y, ci, ok, COLOR[cons])
        _shared(ax, pts["rank_shared"][cons], COLOR[cons], line=sweep)
        if pts["pair"][cons]:
            k, y, ci, ok = pts["pair"][cons]
            _marker(ax, k, y, ci, ok, COLOR[cons], shape="D", ms=7)
        for k, y, ci, _ in pts["rand"][cons]:
            ax.plot([k, k], ci, color=MUTED, lw=1)
            ax.plot(k, y, "x", ms=6, color=MUTED, mew=1.5)
    ax.axhline(0, color=MUTED, lw=0.8, zorder=0)
    ax.axvline(K_MAX, color=GRID, lw=1, ls=":", zorder=0)
    ax.set_xlim(0.5, K_MAX + 0.5)
    _finish(ax, "rank k", "rank sweep", first)


def draw_decode(ax, pts, first):
    for cons in CONSTRUCTIONS:
        pp = pts["decode"][cons]
        ax.plot(
            [p[0] for p in pp], [p[1] for p in pp], "-", color=COLOR[cons], lw=2
        )
    ax.axhline(pts["chance"], color=MUTED, lw=0.8, ls=":")
    ax.set_ylim(0, 1)
    ax.set_ylabel("probe score on the true language")
    ax.set_xlim(0.5, K_MAX + 0.5)
    _finish(ax, "rank k", "decodability", first)


def main():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(
        len(MODELS), 3, figsize=(10, 3.1 * len(MODELS) + 0.6), squeeze=False
    )
    for i, (row, (model, name, n_blocks)) in enumerate(
        zip(axes, MODELS, strict=True)
    ):
        pts = load(model)
        draw_layer(row[0], pts, name, n_blocks, i == 0)
        draw_rank(row[1], pts, i == 0)
        draw_decode(row[2], pts, i == 0)
    handles = [
        lines.Line2D([], [], color=COLOR[c], lw=2, label=c)
        for c in CONSTRUCTIONS
    ]
    handles += [
        lines.Line2D(
            [],
            [],
            color=MUTED,
            lw=2,
            marker="o",
            ms=5,
            label="unshared phones, edited from the block up",
        ),
        lines.Line2D(
            [],
            [],
            color=MUTED,
            lw=2,
            ls="--",
            label="unshared phones, the block alone",
        ),
        lines.Line2D(
            [],
            [],
            ls=":",
            lw=1.4,
            marker="s",
            ms=3.2,
            color=MUTED,
            label="shared phones",
        ),
        lines.Line2D(
            [],
            [],
            ls="none",
            marker="D",
            ms=6,
            color=MUTED,
            label="pair direction",
        ),
        lines.Line2D(
            [],
            [],
            ls="none",
            marker="x",
            ms=6,
            mew=1.5,
            color=MUTED,
            label="random shift",
        ),
        lines.Line2D(
            [],
            [],
            ls="none",
            marker="o",
            ms=5,
            mfc="white",
            mew=1.2,
            color=MUTED,
            label="outside the degradation gate",
        ),
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    style.OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(style.OUT / f"subspace_sweeps.{ext}", dpi=200)
    print(f"-> {style.OUT / 'subspace_sweeps'}.pdf")


if __name__ == "__main__":
    main()
