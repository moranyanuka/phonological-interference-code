"""Figure fig:examples: qualitative examples of interference.

PhoneticXeus's transcripts of one span of a SwitchLingua recording and one
half of a Spliced FLEURS clip, each aligned to the reference phoneme by
phoneme, SEP (hollow) above TOG (filled). Unshared phonemes are bold in the
reference; the output at them is shaded blue when kept, orange, framed and
bold when replaced by a phoneme of the other language, grey for any other
error (∅ marks a deletion). Each panel is an excerpt of whole words (bold on
the sentence line). The examples were picked to illustrate and are not
typical.

Reads ``experiments/1_interference/results/example_transcripts.json`` and
the tracked metadata.

Usage:
  python figures/fig_examples.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
from matplotlib import patches
from matplotlib import pyplot as plt
import style

from phonint import phones
from phonint import recall
from phonint.data import spliced_fleurs
from phonint.data import switchlingua

MUTED = "#898781"
BG = {
    "exact": "#cfe3f3",
    "partner": "#fbd5bd",
    "other": "#e6e5df",
    "deleted": "#e6e5df",
}
FG = {
    "exact": style.INK,
    "partner": "#8a3a00",
    "other": style.SECOND,
    "deleted": MUTED,
}
FRAME = "#d55e00"

# (item, title, sentence before the excerpt, excerpt, after it, the span's
#  words drawn as a slice)
EXAMPLES = [
    (
        "fr_8_0",
        "French–English",
        "… Mayotte. Did you",
        "see the score?",
        "",
        (2, 5),
    ),
    (
        "es__german__02",
        "Spanish–German",
        "… y lagos. Der",
        "Begriff Safari",
        " …",
        (1, 3),
    ),
]
BAND = "Code-switching"
X0, CELL_W, ROW_H, PANEL_GAP = 0.77, 0.2, 0.195, 0.52
FS = 9.0
WIDTH = 5.5


def _strip(s):
    return "".join(c for c in s.lower() if c.isalnum())


def _context(e):
    """Returns (words of the span, unshared set, other language's inventory)."""
    if e["set"] == "switchlingua":
        item = switchlingua.items()[e["item"]]
        words = [w for w in item["words"] if w["lang"] == e["lang"]]
        spec = switchlingua.unshared()[item["pair"]]
        other = next(x for x in item["pair"].split("-") if x != e["lang"])
    else:
        clip = spliced_fleurs.clips()[e["item"]]
        words = clip["halves"][e["side"]]["words"]
        pk = spliced_fleurs.pair_key(clip["lang_a"], clip["lang_b"])
        spec = spliced_fleurs.unshared()[pk]
        other = spliced_fleurs.partner(clip, e["side"])
    return words, spec["unshared"][e["lang"]], spec["inventory"][other]


def _cells(gold, hyp, unshared, other_inv):
    realized, _ = phones.columns(list(gold), list(hyp))
    out = []
    for x, r in zip(gold, realized, strict=True):
        if recall.fold(x) not in unshared:
            out.append((r, None))
        elif r is None:
            out.append((None, "deleted"))
        elif recall.fold(r) == recall.fold(x):
            out.append((r, "exact"))
        elif recall.fold(r) in other_inv:
            out.append((r, "partner"))
        else:
            out.append((r, "other"))
    return out


def panels():
    p = style.results(
        "experiments", "1_interference", "results", "example_transcripts.json"
    )
    by = {
        e["item"]: e
        for e in json.loads(p.read_text(encoding="utf-8"))["examples"]
    }
    out = []
    for item, title, before, span, after, (w0, w1) in EXAMPLES:
        e = by[item]
        words, unshared, other_inv = _context(e)
        gold = e["gold"]
        assert [q for w in words for q in w["phones"]] == gold, item
        assert _strip(span) == _strip("".join(w["w"] for w in words[w0:w1]))
        head = "".join(w["w"] for w in words[:w0])
        assert _strip(before).endswith(_strip(head)), item
        ends = [0]
        for w in words:
            ends.append(ends[-1] + len(w["phones"]))
        lo, hi = ends[w0], ends[w1]
        rows = [
            (cond, _cells(gold, e[key], unshared, other_inv)[lo:hi])
            for cond, key in (("SEP", "sep"), ("TOG", "tog"))
        ]
        mk = [recall.fold(x) in unshared for x in gold]
        out.append(
            {
                "title": title,
                "before": before,
                "span": span,
                "after": after,
                "gold": gold[lo:hi],
                "mk": mk[lo:hi],
                "rows": rows,
                "dots": (lo > 0, hi < len(gold)),
            }
        )
    return out


def _after(ax, t):
    bb = t.get_window_extent(ax.figure.canvas.get_renderer())
    return ax.transData.inverted().transform((bb.x1, bb.y0))[0]


def _cell(ax, x, y, tok, o, ink=False):
    if o in BG:
        ax.add_patch(
            patches.Rectangle(
                (x + 0.01, y + 0.012),
                CELL_W - 0.02,
                ROW_H - 0.024,
                facecolor=BG[o],
                edgecolor=FRAME if o == "partner" else "none",
                lw=0.7,
            )
        )
    if o == "ref":
        color = style.INK
    else:
        color = FG.get(o, style.INK if ink else MUTED)
    ax.text(
        x + CELL_W / 2,
        y + ROW_H / 2,
        tok if tok else "∅",
        fontsize=FS,
        color=color,
        ha="center",
        va="center",
        fontweight="bold" if o in ("ref", "partner") else "normal",
    )


def draw_grid(ax, p, x0, y, labels):
    """Draws one panel with its top at ``y``; returns the y below it."""
    ax.text(
        x0 + 0.03,
        y + 0.10,
        p["title"],
        fontsize=FS - 0.5,
        fontweight="bold",
        color=style.INK,
        va="center",
    )
    kw = {"fontsize": FS - 1, "va": "center", "fontstyle": "italic"}
    t = ax.text(
        x0 + 0.03, y + 0.28, p["before"] + " ", color=style.SECOND, **kw
    )
    t = ax.text(
        _after(ax, t),
        y + 0.28,
        p["span"],
        color=style.INK,
        fontweight="bold",
        **kw,
    )
    t = ax.text(_after(ax, t), y + 0.28, p["after"], color=style.SECOND, **kw)
    p["text_end"] = _after(ax, t)
    y += 0.41
    ref = [
        (g, "ref" if m else None)
        for g, m in zip(p["gold"], p["mk"], strict=True)
    ]
    for cond, cells in [(None, ref)] + p["rows"]:
        yc = y + ROW_H / 2
        if labels and cond is None:
            ax.text(
                0.02,
                yc,
                "reference",
                fontsize=FS - 1,
                color=style.SECOND,
                va="center",
            )
        elif labels:
            ax.plot(
                [0.07],
                [yc],
                marker="o",
                ms=4.2,
                mew=1.1,
                color=style.INK,
                clip_on=False,
                markerfacecolor=style.SURF if cond == "SEP" else style.INK,
            )
            ax.text(
                0.07 + 0.08,
                yc,
                cond,
                fontsize=FS - 1.5,
                color=style.INK,
                va="center",
            )
        for j, (tok, o) in enumerate(cells):
            _cell(ax, x0 + j * CELL_W, y, tok, o, cond is None)
        xs = (x0 - CELL_W * 0.45, x0 + len(cells) * CELL_W + CELL_W * 0.45)
        for on, xd in zip(p["dots"], xs, strict=True):
            if on:
                ax.text(
                    xd,
                    yc,
                    "…",
                    fontsize=FS,
                    color=MUTED,
                    va="center",
                    ha="center",
                )
        y += ROW_H
    return y


def draw_band(ax, name, ps, y):
    ax.plot([0, WIDTH], [y - 0.03, y - 0.03], color=style.GRID, lw=0.8)
    ax.text(
        0.02,
        y + 0.10,
        name.upper(),
        fontsize=FS - 2.5,
        color=MUTED,
        va="center",
    )
    y += 0.17
    x, bottom = X0, y
    for i, p in enumerate(ps):
        bottom = max(bottom, draw_grid(ax, p, x, y, i == 0))
        x += len(p["gold"]) * CELL_W + PANEL_GAP
        limit = x - 0.05 if i + 1 < len(ps) else WIDTH
        assert p["text_end"] <= limit, f"{p['title']}: sentence runs over"
        right = x - PANEL_GAP + (CELL_W if p["dots"][1] else 0)
        assert right <= WIDTH, "the band is wider than the page"
    return bottom


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    ps = panels()
    height = 8.0
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(height, 0)
    ax.axis("off")
    fig.canvas.draw()
    y = draw_band(ax, BAND, ps, 0.05) + 0.04
    fig.set_size_inches(WIDTH, y)
    ax.set_ylim(y, 0)
    style.save(fig, "examples")


if __name__ == "__main__":
    main()
