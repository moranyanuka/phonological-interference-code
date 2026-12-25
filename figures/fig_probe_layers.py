"""Figure fig:probe: language probe score by layer.

One panel per model (POWSM, PhoneticXeus, the TTS language model): the mean
probe score on the true language over held-out speakers, and over held-out
speakers and corpus (each language read by the probe fitted without its
corpus), with chance and the saturation layer (the first layer within 0.01
of the best). The input embedding (layer -1) is left out.

Usage:
  python figures/fig_probe_layers.py
"""

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import matplotlib

matplotlib.use("Agg")
from matplotlib import gridspec
from matplotlib import pyplot as plt
import style

MODELS = [
    ("powsm", "POWSM"),
    ("xeus", "PhoneticXeus"),
    ("cv3", "CosyVoice3 TTS"),
]
IN_CORPUS = "#2a78d6"
X_CORPUS = "#7a5ea8"
MUTED = "#898781"


def load(model):
    name = f"layers_{model}.json"
    if model == "cv3":
        p = style.results("tts", "experiments", "2_probe", "results", name)
    else:
        p = style.results("experiments", "2_probe", "results", name)
    return json.loads(p.read_text(encoding="utf-8"))


def curves(d):
    """Returns (layers, held-out score, held-out-corpus score, saturation)."""
    rows = [r for r in d["per_layer"] if r["layer"] >= 0]
    return (
        [r["layer"] for r in rows],
        [r["prob"] for r in rows],
        [r["heldout_corpus"]["prob"] for r in rows],
        d["saturation"]["layer"],
    )


def panel(ax, d, name, show_ylabel):
    layers, main, xc, sat = curves(d)
    xs = list(range(len(layers)))
    ax.plot(
        xs,
        main,
        color=IN_CORPUS,
        lw=2.0,
        marker="o",
        ms=3.4,
        zorder=4,
        label="held-out speakers",
        solid_capstyle="round",
    )
    ax.plot(
        xs,
        xc,
        color=X_CORPUS,
        lw=2.0,
        ls=(0, (4, 1.8)),
        marker="s",
        ms=3.2,
        zorder=3,
        label="held-out speakers and corpus",
    )
    ax.axhline(
        d["chance"],
        color=MUTED,
        lw=1.3,
        ls=(0, (1, 2)),
        zorder=2,
        label="chance",
    )
    ax.axvline(
        layers.index(sat),
        color=MUTED,
        lw=0.9,
        zorder=1,
        label="saturation layer",
    )
    ax.set_ylim(-0.03, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in layers], fontsize=7.2)
    if len(xs) > 12:
        for t in ax.get_xticklabels()[1::2]:
            t.set_visible(False)
    ax.set_xlabel("layer", fontsize=8.2, color=style.SECOND, labelpad=2)
    if show_ylabel:
        ax.set_ylabel(
            "mean probe score of the true language",
            fontsize=8.5,
            color=style.SECOND,
        )
    ax.set_title(name, fontsize=9.5, color=style.INK, pad=7)
    style.clean_axes(ax)
    ax.grid(False)
    ax.grid(axis="y", color=style.GRID, lw=0.7)
    ax.tick_params(colors=style.SECOND, labelsize=8, length=3)


def main():
    data = [load(m) for m, _ in MODELS]
    widths = [max(6, len(curves(d)[0])) for d in data]
    fig = plt.figure(figsize=(7.2, 3.1), constrained_layout=True)
    fig.patch.set_facecolor(style.SURF)
    gs = gridspec.GridSpec(
        1, len(MODELS), figure=fig, width_ratios=widths, wspace=0.05
    )
    axes = [fig.add_subplot(gs[0, j]) for j in range(len(MODELS))]
    for j, (d, (_, name)) in enumerate(zip(data, MODELS, strict=True)):
        panel(axes[j], d, name, show_ylabel=j == 0)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        h,
        labels,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=7.8,
        handlelength=1.9,
        columnspacing=2.0,
    )
    style.save(fig, "probe_layers")
    for d, (_, name) in zip(data, MODELS, strict=True):
        sat = d["saturation"]
        print(
            f"{name}: saturates L{sat['layer']} "
            f"(best L{sat['max_layer']} {sat['max']:.3f})"
        )


if __name__ == "__main__":
    main()
