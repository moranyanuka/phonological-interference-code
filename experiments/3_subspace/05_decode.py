"""Decodes the item set under each edit of the language subspace (GPU).

Usage:
  python experiments/3_subspace/05_decode.py --model xeus --tier report \
      --arms @report:14:12:13
  python experiments/3_subspace/05_decode.py --model powsm --tier select \
      --arms @layers --shard 0 --n-shards 4

Arm tags and presets are defined in `phonint.steer`. The development tier
carries the sweeps (``@layers``, ``@ranks``, ``@controls``, ``@pair``), the
test tier ``@report:<start>:12:13``. Greedy CTC over the encoder's CTC head,
one utterance at a time; every frame of the clip is edited. A random arm takes
its per-block shift length from its partner's row, so partners are decoded
first. Resumable: rows already in
``work/subspace/decodes/<model>_<tier>/shard<i>of<n>.jsonl`` are skipped.
"""

import argparse
import importlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np

from phonint import edit
from phonint import paths
from phonint import steer
from phonint import subspace
from phonint.data import ipapack

ORDER = {"base": 0, "set": 1, "erase": 1, "pair": 1, "rand": 2, "pairrand": 2}


def site_check(mod, model, hooks, wav, bases_of):
    """Checks the hooks around one clip.

    Disarmed hooks are an exact identity, and an edit at block b leaves every
    earlier layer unchanged.
    """
    import torch

    nb = len(hooks)
    layers = list(range(-1, nb + 1))
    for h in hooks.values():
        h.disarm()
    ref = mod.encode(model, wav, layers=layers, want_ctc=False)["H"]
    b = nb // 2
    for cons in steer.CONSTRUCTIONS:
        bb = bases_of(cons, b)
        hooks[b].arm_target(bb.A, bb.B, bb.C[0])
        with torch.no_grad():
            ed = mod.encode(model, wav, layers=layers, want_ctc=False)["H"]
        fired = hooks[b].n_fired
        hooks[b].disarm()
        diff = np.abs(ed - ref).max(axis=(1, 2))
        below = [
            k for k, v in zip(layers, diff, strict=True) if k < b and v != 0
        ]
        same = [
            k for k, v in zip(layers, diff, strict=True) if k >= b and v == 0
        ]
        if fired != 1 or below or same:
            raise SystemExit(
                f"Site check failed at block {b} ({cons}): fired {fired}, "
                f"changed {below}, unchanged {same}."
            )
    again = mod.encode(model, wav, layers=layers, want_ctc=False)["H"]
    if not np.array_equal(again, ref):
        raise SystemExit("Disarmed hooks changed the encode.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, choices=("powsm", "xeus"))
    ap.add_argument("--tier", required=True, choices=steer.TIERS)
    ap.add_argument("--arms", required=True)
    ap.add_argument(
        "--n-per-lang",
        type=int,
        default=None,
        help="only the first N items per language",
    )
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch

    mod = importlib.import_module(f"phonint.models.{a.model}")
    nb = subspace.N_BLOCKS[a.model]
    arms = [steer.parse_arm(t) for t in steer.expand_arms(a.arms, nb)]
    arms.sort(key=lambda x: ORDER[x["kind"]])
    items = steer.load_items(a.tier)
    if a.n_per_lang is not None:
        items = [it for it in items if it["order"] < a.n_per_lang]
    items.sort(key=lambda it: (it["lang"], it["order"]))
    items = items[a.shard :: a.n_shards]

    out_p = paths.work(
        steer.SECTION,
        "decodes",
        f"{a.model}_{a.tier}",
        f"shard{a.shard}of{a.n_shards}.jsonl",
    )
    done = {}
    if out_p.exists():
        for r in paths.read_jsonl(out_p):
            done[(r["utt"], r["arm"])] = r
    todo = sum(
        1 for it in items for x in arms if (it["utt"], x["tag"]) not in done
    )
    print(f"{a.model} {a.tier}: {len(items)} items x {len(arms)} arms, {todo}")
    if not todo:
        return

    model = mod.load(device=a.device)
    if mod.n_blocks(model) != nb:
        raise SystemExit(f"{a.model} has {mod.n_blocks(model)} blocks.")
    dec = mod.CTC(model)
    cache = {}

    def bases_of(cons, b):
        if (cons, b) not in cache:
            cache[(cons, b)] = subspace.load(a.model, b, cons)
        return cache[(cons, b)]

    hooks = {b: edit.Edit(m) for b, m in enumerate(mod.blocks(model))}
    site_check(mod, model, hooks, ipapack.load(items[0])[0], bases_of)

    with open(out_p, "a", encoding="utf-8") as fout:
        for i, it in enumerate(items):
            pend = [x for x in arms if (it["utt"], x["tag"]) not in done]
            if not pend:
                continue
            wav, sr = ipapack.load(it)
            for x in pend:
                partner = done.get((it["utt"], x.get("partner")))
                edits = steer.arm_edits(x, it, bases_of, nb, partner)
                if edits is None:
                    continue
                try:
                    for b, (method, args) in edits.items():
                        getattr(hooks[b], method)(*args)
                    with torch.no_grad():
                        o = mod.encode(model, wav, sr, layers=[nb])
                    fired = {b: hooks[b].n_fired for b in edits}
                    disp = {str(b): hooks[b].disp for b in edits}
                finally:
                    for h in hooks.values():
                        h.disarm()
                if any(n != 1 for n in fired.values()):
                    raise SystemExit(f"{x['tag']}: hooks fired {fired}.")
                row = {
                    "utt": it["utt"],
                    "model": a.model,
                    "tier": a.tier,
                    "arm": x["tag"],
                    "target": steer.target_of(x, it),
                    "phones": dec.from_logp(o["ctc"]),
                    "n_frames": int(o["n_frames"]),
                    "blocks": sorted(edits),
                    "disp": disp,
                }
                done[(it["utt"], x["tag"])] = row
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(items):
                print(f"{i + 1}/{len(items)} items", flush=True)


if __name__ == "__main__":
    main()
