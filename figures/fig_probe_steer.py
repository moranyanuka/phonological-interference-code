"""Figures fig:probedelta (a) and fig:steer (b), set side by side in one float.

(a) The probe score on each span's own language, the span processed without
the other language (SEP, hollow) and with it (TOG, filled), on SwitchLingua
and Spliced FLEURS. (b) Recall of the unshared (red) and shared (grey)
phonemes of monolingual utterances, unedited (hollow) and with the language
subspace set to language B's centroid (filled). POWSM's probe reads its
encoder; its steered recall is the CTC head's.

Both plots share one height and margins in inches, and their widths are in
the ratio of the subfigure widths (0.60 : 0.38), so the rows line up when
LaTeX scales both to the page.

Usage:
  python figures/fig_probe_steer.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
from matplotlib import lines
from matplotlib import pyplot as plt
import style

PROBE = "#2c5d8f"
SETS = [("SwitchLingua", "switchlingua"), ("Spliced FLEURS", "spliced")]
ROWS = [
    ("TTS (CosyVoice)", "cv3"),
    ("PhoneticXeus", "xeus"),
    ("POWSM", "powsm"),
]
A_W, B_W, H = 4.35, 2.75, 2.45
LEFT, RIGHT, TOP, BOTTOM = 1.2, 0.12, 0.30, 0.92
FS = 8.6


def _read(*parts):
    return json.loads(style.results(*parts).read_text(encoding="utf-8"))


def load_probe():
    """Returns ``[{set, model, sep, tog, delta}]`` in figure order."""
    rows = []
    for setname, dataset in SETS:
        for _, model in ROWS:
            name = f"{dataset}_{model}.json"
            if model == "cv3":
                d = _read("tts", "experiments", "2_probe", "results", name)
            else:
                d = _read("experiments", "2_probe", "results", name)
            sep = d["p_own_sep"]["value"]
            tog = d["p_own_tog"]["value"]
            delta = d["delta"]["value"]
            assert abs(delta - (sep - tog)) < 1e-9, (name, "delta != sep - tog")
            rows.append(
                {
                    "set": setname,
                    "model": model,
                    "sep": sep,
                    "tog": tog,
                    "delta": delta,
                }
            )
    return rows


def load_steer():
    """Returns ``{model: {unshared: (base, delta), shared: (base, delta)}}``.

    The edit sets the rank-15 whitened coordinates to B's centroid at every
    block from the selected start block up.
    """
    out = {}
    for _, model in ROWS:
        if model == "cv3":
            d = _read(
                "tts",
                "experiments",
                "3_subspace",
                "results",
                "steering_tts.json",
            )
            arm, keys = d["arms"]["toward_B"], ("lenient", "shared")
            levels = ("recall_lenient", "recall_shared")
        else:
            res = ("experiments", "3_subspace", "results")
            sel = _read(*res, f"steer_{model}_select.json")["selection"]
            start = sel["whitened"]["start_star"]
            d = _read(*res, f"steer_{model}_report.json")
            arm = d["arms"][f"set:whitened:L{start}:k15:cum:B"]
            keys = ("lenient", "unmarked")
            levels = ("recall_lenient", "recall_unmarked")
        base = d["arms"]["base"]["levels"]
        tiers = {}
        for tier, key, level in zip(
            ("unshared", "shared"), keys, levels, strict=True
        ):
            delta = arm["delta"][key]
            assert abs(delta["base"] - base[level]["value"]) < 1e-9
            tiers[tier] = (delta["base"], delta["value"])
        out[model] = tiers
    return out


def dumbbell(ax, y, hollow, filled, color, label, where):
    ax.plot(
        [hollow, filled],
        [y, y],
        color=color,
        lw=2.0,
        zorder=1,
        solid_capstyle="round",
    )
    ax.scatter(
        [hollow],
        [y],
        s=26,
        facecolor=style.SURF,
        edgecolor=color,
        lw=1.5,
        zorder=3,
        clip_on=False,
    )
    ax.scatter([filled], [y], s=26, color=color, zorder=3, clip_on=False)
    if where == "below":
        ax.text(
            filled - 0.03,
            y - 0.2,
            label,
            ha="left",
            va="top",
            fontsize=FS - 0.4,
            color=color,
        )
    else:
        ax.text(
            hollow + 0.045,
            y,
            label,
            ha="left",
            va="center",
            fontsize=FS - 0.4,
            color=color,
        )


def axes_style(ax, xlabel, title, right=1.0):
    ax.set_xlim(0, right)
    ax.spines["bottom"].set_bounds(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "", "0.5", "", "1"])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=FS, color=style.SECOND, labelpad=3)
    ax.set_title(title, fontsize=FS + 1.2, color=style.INK, pad=5)
    ax.tick_params(axis="x", labelsize=FS, colors=style.SECOND)
    ax.tick_params(axis="y", length=0)
    style.clean_axes(ax)
    for g, x in zip(ax.get_xgridlines(), ax.get_xticks(), strict=True):
        g.set_visible(x <= 1.0)
    ax.set_ylim(-0.7, len(ROWS) - 0.45)


def canvas(width, ncols, wspace):
    fig, axes = plt.subplots(
        1, ncols, figsize=(width, H), sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=LEFT / width,
        right=1 - RIGHT / width,
        top=1 - TOP / H,
        bottom=BOTTOM / H,
        wspace=wspace,
    )
    fig.patch.set_facecolor(style.SURF)
    axes = axes[0]
    axes[0].set_yticks(range(len(ROWS)))
    axes[0].set_yticklabels(
        [label for label, _ in ROWS][::-1], fontsize=FS + 0.6, color=style.INK
    )
    return fig, axes


def legend(fig, handles):
    x = 0.5 + (LEFT - RIGHT) / 2 / fig.get_figwidth()
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(x, 0),
        ncol=2,
        frameon=False,
        fontsize=FS - 0.4,
        columnspacing=1.2,
        handlelength=1.5,
        borderaxespad=0.2,
    )


def draw_probe(rows):
    n = len(ROWS)
    fig, axes = canvas(A_W, 2, 0.16)
    for ax, (setname, _) in zip(axes, SETS, strict=True):
        by = {r["model"]: r for r in rows if r["set"] == setname}
        for i, (_, model) in enumerate(ROWS):
            r = by[model]
            dumbbell(
                ax,
                n - 1 - i,
                r["sep"],
                r["tog"],
                PROBE,
                rf"$\Delta$={r['delta']:.2f}",
                "below",
            )
        ax.axvline(1 / 16, color=style.AXIS, lw=0.8, ls=(0, (2, 2)), zorder=0)
        axes_style(ax, None, setname)
    xlabel = "probe score on the span's own language"
    axes[0].set_xlabel(xlabel, fontsize=FS, color=style.SECOND, labelpad=3)
    fig.canvas.draw()
    box = axes[0].xaxis.label.get_window_extent()
    y0 = fig.transFigure.inverted().transform(box)[0][1]
    axes[0].set_xlabel("")
    x0, x1 = axes[0].get_position().x0, axes[1].get_position().x1
    fig.text(
        (x0 + x1) / 2,
        y0,
        xlabel,
        ha="center",
        va="bottom",
        fontsize=FS,
        color=style.SECOND,
    )
    legend(
        fig,
        [
            lines.Line2D(
                [],
                [],
                color=PROBE,
                marker="o",
                markerfacecolor=style.SURF,
                ls="",
                label="span alone (SEP)",
            ),
            lines.Line2D(
                [],
                [],
                color=PROBE,
                marker="o",
                ls="",
                label="both languages (TOG)",
            ),
            lines.Line2D(
                [],
                [],
                color=style.AXIS,
                ls=(0, (2, 2)),
                lw=0.8,
                label="chance",
            ),
        ],
    )
    style.save(fig, "probe_steer_a")


def draw_steer(steer):
    n = len(ROWS)
    fig, axes = canvas(B_W, 1, 0)
    ax = axes[0]
    for i, (_, model) in enumerate(ROWS):
        y = n - 1 - i
        base, d = steer[model]["shared"]
        dumbbell(ax, y + 0.18, base, base - d, style.REST, f"{d:.2f}", "right")
        base, d = steer[model]["unshared"]
        dumbbell(
            ax,
            y - 0.18,
            base,
            base - d,
            style.MARK,
            rf"$\Delta$={d:.2f}",
            "right",
        )
    axes_style(ax, "recall", "Edit toward $B$", right=1.22)
    legend(
        fig,
        [
            lines.Line2D([], [], color=style.MARK, lw=2, label="unshared"),
            lines.Line2D([], [], color=style.REST, lw=2, label="shared"),
            lines.Line2D(
                [],
                [],
                color=style.INK,
                marker="o",
                markerfacecolor=style.SURF,
                ls="",
                label="unedited",
            ),
            lines.Line2D(
                [], [], color=style.INK, marker="o", ls="", label="edited"
            ),
        ],
    )
    style.save(fig, "probe_steer_b")


def main():
    probe, steer = load_probe(), load_steer()
    draw_probe(probe)
    draw_steer(steer)
    for label, model in ROWS:
        line = "   ".join(
            f"{r['set']}: {r['sep']:.3f}->{r['tog']:.3f} Δ={r['delta']:.3f}"
            for r in probe
            if r["model"] == model
        )
        u, s = steer[model]["unshared"][1], steer[model]["shared"][1]
        print(f"{label:<16} {line}   edit: Δ {u:.3f} unshared, {s:.3f} shared")


if __name__ == "__main__":
    main()
