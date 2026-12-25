"""Figure fig:bleed.

Per model, recall of the worse span (r_min) from SEP (hollow) to TOG (filled),
for unshared phonemes (red; the bar is Δ) and for the shared phonemes of the
same spans (grey). On Spliced FLEURS, SEP is each half beside a same-language
half, so the drop drawn is same -> tog.

Usage:
  python figures/fig_bleed.py
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
from matplotlib import lines
from matplotlib import pyplot as plt
import style

ROWS = [
    ("TTS (CosyVoice)", "tts"),
    ("Phone rec. (PhoneticXeus)", "xeus"),
    ("Phone rec. (POWSM, CTC head)", "powsm"),
    ("Phone rec. (POWSM, attn. decoder)", "powsm_att"),
]
SETS = ["SwitchLingua", "Spliced FLEURS"]


def _path(model, dataset):
    name = f"{dataset}_{model}.json"
    if model == "tts":
        return style.results(
            "tts", "experiments", "1_interference", "results", name
        )
    return style.results("experiments", "1_interference", "results", name)


def _ci(v):
    return v["value"], tuple(v["ci"])


def load():
    """Returns one row per model and dataset, in figure order."""
    rows = []
    for setname, dataset, sep, cmp in (
        (SETS[0], "switchlingua", "sep", None),
        (SETS[1], "spliced", "same", "same_to_tog"),
    ):
        for label, model in ROWS:
            r = json.loads(_path(model, dataset).read_text(encoding="utf-8"))
            lv = r["levels"]
            c = r["compare"][cmp] if cmp else r["compare"]
            tiers = {}
            for tier, key in (("unshared", "lenient"), ("shared", "shared")):
                tiers[tier] = (
                    lv[sep][key]["value"],
                    lv["tog"][key]["value"],
                    _ci(c[key]),
                    _ci(c[f"{key}_rel"]),
                )
            rows.append(
                {
                    "set": setname,
                    "model": label,
                    **tiers,
                    "n": c["lenient"]["n"],
                }
            )
    return rows


def dumbbell(ax, y, lo, hi, color, label):
    ax.plot([lo, hi], [y, y], color=color, lw=2.0, zorder=1)
    ax.scatter(
        [lo], [y], s=26, facecolor=style.SURF, edgecolor=color, lw=1.5, zorder=3
    )
    ax.scatter([hi], [y], s=26, color=color, zorder=3)
    ax.text(
        lo + 0.03, y, label, ha="left", va="center", fontsize=8.6, color=color
    )


def draw(rows):
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.2), sharey=True, constrained_layout=True
    )
    fig.patch.set_facecolor(style.SURF)
    for ax, setname in zip(axes, SETS, strict=True):
        rr = [r for r in rows if r["set"] == setname]
        for i, r in enumerate(rr):
            y = len(rr) - 1 - i
            us, ut, (ud, _), _ = r["shared"]
            ms, mt, (md, _), _ = r["unshared"]
            dumbbell(ax, y + 0.18, us, ut, style.REST, f"{ud:.2f}")
            dumbbell(ax, y - 0.18, ms, mt, style.MARK, rf"$\Delta$={md:.2f}")
        ax.set_yticks(range(len(rr)))
        ax.set_yticklabels(
            [r["model"] for r in rr][::-1], fontsize=9.6, color=style.INK
        )
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(rr) - 0.4)
        ax.set_xlabel(
            r"recall of the worse span, $r_{\min}$",
            fontsize=9.6,
            color=style.SECOND,
            labelpad=3,
        )
        ax.set_title(setname, fontsize=11, color=style.INK, pad=6)
        ax.tick_params(axis="x", labelsize=8.8, colors=style.SECOND)
        ax.tick_params(axis="y", length=0)
        style.clean_axes(ax)
    handles = [
        lines.Line2D(
            [],
            [],
            color=style.MARK,
            lw=2,
            marker="o",
            markerfacecolor=style.SURF,
            label="unshared phonemes",
        ),
        lines.Line2D(
            [],
            [],
            color=style.REST,
            lw=2,
            marker="o",
            markerfacecolor=style.SURF,
            label="shared phonemes (rest of span)",
        ),
        lines.Line2D(
            [],
            [],
            color=style.INK,
            marker="o",
            markerfacecolor=style.SURF,
            ls="",
            label="SEP",
        ),
        lines.Line2D([], [], color=style.INK, marker="o", ls="", label="TOG"),
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=9.2,
        columnspacing=1.6,
    )
    style.save(fig, "bleed")


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    draw(load())


if __name__ == "__main__":
    main()
