# Figures

Each script reads only the tracked results under `experiments/*/results/` and
`tts/experiments/*/results/` (`fig_unshared.py` and `fig_examples.py` also the
tracked `metadata/`), so none needs `$PI_DATA`. Outputs go to
`figures/out/`. Run from the repository root with the core environment:

    python figures/fig_bleed.py

| script | output | paper |
|---|---|---|
| `fig_bleed.py` | `bleed.{pdf,png}` | Figure `fig:bleed` (the full numbers are in `REPRODUCE.md`, section 1) |
| `fig_probe_steer.py` | `probe_steer_a.{pdf,png}`, `probe_steer_b.{pdf,png}` | Figure `fig:probedelta` (a) and `fig:steer` (b) |
| `fig_probe_layers.py` | `probe_layers.{pdf,png}` | Figure `fig:probe` |
| `fig_sweeps.py` | `subspace_sweeps.{pdf,png}` | Figure `fig:sweeps` |
| `fig_unshared.py` | `unshared_table.tex` | Table `tab:unsharedfull` |
| `fig_examples.py` | `examples.{pdf,png}` | Figure `fig:examples` |

`style.py` holds the shared colours, axis styling and output path.

`assets/interference.png`, shown in the main README, is the output of `fig_bleed.py`;
`assets/overview.png` is the paper's Figure 1, which is drawn by hand.
