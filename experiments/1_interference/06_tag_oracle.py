"""POWSM's attention decoder under ``<unk>`` against each span's own tag.

Usage:
  python experiments/1_interference/06_tag_oracle.py

Reads the ``powsm_att`` and ``powsm_atttag`` decodes of both sets. Per
recording (SwitchLingua, SEP to TOG) or clip (Spliced FLEURS, same to tog),
``tag_effect = Δ(<unk>) − Δ(own tag)`` over the units both decodes measure;
positive means the tag lowers interference. Δ is the lenient r_min drop each
set's scorer reports, and each row's Δ on its own units is checked against
``results/{switchlingua,spliced}_<model>.json`` first. Writes
``results/tag_oracle.json``.
"""

import importlib.util
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import interference
from phonint import paths
from phonint import stats
from phonint.data import spliced_fleurs
from phonint.data import switchlingua

HERE = pathlib.Path(__file__).resolve().parent
MODELS = ("powsm_att", "powsm_atttag")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def switchlingua_drops(model):
    """Returns ``{recording: Δ}`` as ``03_score_switchlingua.py`` scores it."""
    sc = _script("03_score_switchlingua")
    its = switchlingua.items()
    spec = switchlingua.unshared(its)
    cells = []
    for cond in sc.conditions(model, its):
        cc = {}
        for k, sp in cond.items():
            s = spec[its[k]["pair"]]
            c = interference.cell(
                [switchlingua.recording_tiers(its[k], sp, s)],
                list(s["unshared"]),
            )
            if c is not None:
                cc[k] = c
        cells.append(cc)
    return dict(interference.drop(cells[0], cells[1], "lenient"))


def spliced_drops(model):
    """Returns ``{clip: Δ}`` as ``05_score_spliced.py`` scores it."""
    sc = _script("05_score_spliced")
    cs = spliced_fleurs.clips()
    cells = sc.clip_cells(
        spliced_fleurs.decodes(model), cs, spliced_fleurs.unshared(cs)
    )
    both = set.intersection(
        *(
            {k for k, c in cc.items() if c and c["lenient"] is not None}
            for cc in cells.values()
        )
    )
    sub = {n: {k: cc[k] for k in both} for n, cc in cells.items()}
    return dict(interference.drop(sub["same"], sub["tog"], "lenient"))


def check(drops, published):
    """Requires Δ and n on a row's own units to equal its results file."""
    v = stats.seqsum(drops.values()) / len(drops)
    p = paths.read_json(published)
    p = p["compare"].get("same_to_tog", p["compare"])["lenient"]
    if abs(v - p["value"]) > 1e-12 or len(drops) != p["n"]:
        raise SystemExit(
            f"{published.name}: Δ {v} on {len(drops)} units, "
            f"published {p['value']} on {p['n']}"
        )


def paired(drops):
    ks = sorted(set(drops[MODELS[0]]) & set(drops[MODELS[1]]))
    return {
        "n_measurable": {m: len(drops[m]) for m in MODELS},
        "n_both": len(ks),
        "delta": {
            m: stats.boot([(k, drops[m][k]) for k in ks]) for m in MODELS
        },
        "tag_effect": stats.boot(
            [(k, drops[MODELS[0]][k] - drops[MODELS[1]][k]) for k in ks]
        ),
    }


def main():
    res = paths.results("1_interference")
    out = {}
    for name, fn in (
        ("switchlingua", switchlingua_drops),
        ("spliced", spliced_drops),
    ):
        drops = {}
        for m in MODELS:
            drops[m] = fn(m)
            check(drops[m], res / f"{name}_{m}.json")
        out[name] = paired(drops)
    out = stats.resolve(out, workers=6)
    p = paths.write_json(res / "tag_oracle.json", out)
    for name, r in out.items():
        t = r["tag_effect"]
        print(
            f"{name}: {r['n_both']} units, tag effect {t['value']:+.3f} "
            f"[{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}]"
        )
    print(f"-> {p}")


if __name__ == "__main__":
    main()
