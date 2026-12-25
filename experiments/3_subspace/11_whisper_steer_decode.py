"""Edits Whisper's encoder and reads its language token and transcripts (GPU).

Usage:
  python experiments/3_subspace/11_whisper_steer_decode.py --tier select \
      --readout token --n-per-lang 16 --arms @wlayers,@ranks:whitened:21
  python experiments/3_subspace/11_whisper_steer_decode.py --tier report \
      --readout text --arms @wreport:21:13 --batch-utts 2

Each (utterance, arm) gets one encoder pass with its edit, on the clip's own
frames of the 30 s window (the padding after the clip is not edited). On those
states the language token is read (``lang_probs``: the probability of each
language code), and with ``--readout text`` two greedy decodes: ``free``
(Whisper picks the language) and ``forced`` (the token of A is given).
States are read in batches of ``--batch-utts`` utterances. Presets:
``@wlayers`` (every start block, both constructions, rank 15) and
``@wreport:<start>:<k>`` (rank 15 toward B and C, two random shifts, erasure,
the pair arms, and rank k toward B), besides `phonint.steer.expand_arms`.
Writes ``work/subspace/whisper_decodes/<tier>_<readout>/shard<i>of<n>.jsonl``;
resumable.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import edit
from phonint import paths
from phonint import steer
from phonint import subspace
from phonint.data import ipapack
from phonint.models import whisper as wm

NB = subspace.N_BLOCKS["whisper"]
CODES = ("en", "el", "es", "fr", "de", "hi", "hu", "it", "ka", "ko", "pl")
CODES += ("th", "tr", "vi", "ur")
DECODE_OPTS = {
    "task": "transcribe",
    "temperature": 0.0,
    "beam_size": None,
    "without_timestamps": True,
    "fp16": True,
}
ORDER = {"base": 0, "set": 1, "erase": 1, "pair": 1, "rand": 2, "pairrand": 2}


def items_of(tier, n_per_lang=None):
    items = [
        it
        for it in paths.read_jsonl(
            paths.work(steer.SECTION, "whisper_items.jsonl")
        )
        if it["tier"] == tier
    ]
    items.sort(key=lambda it: (it["lang"], it["order"]))
    if n_per_lang is None:
        return items
    seen = {}
    keep = []
    for it in items:
        if seen.get(it["lang"], 0) < n_per_lang:
            keep.append(it)
            seen[it["lang"]] = seen.get(it["lang"], 0) + 1
    return keep


def expand(spec):
    out = []
    for t in spec.split(","):
        f = t.split(":")
        if t == "@wlayers":
            out.append("base")
            out += [
                f"set:{c}:L{s}:k15:cum:B"
                for c in steer.CONSTRUCTIONS
                for s in range(NB)
            ]
        elif f[0] == "@wreport":
            s, k, c = int(f[1]), int(f[2]), "whitened"
            out += [
                "base",
                f"set:{c}:L{s}:k15:cum:B",
                f"set:{c}:L{s}:k15:cum:C",
                f"rand:{c}:L{s}:k15:cum:s1",
                f"rand:{c}:L{s}:k15:cum:s2",
                f"erase:{c}:L{s}:k15:cum",
                f"pair:{c}:L{s}:cum:B",
                f"pair:{c}:L{s}:cum:C",
                f"pairrand:{c}:L{s}:cum:s1",
                f"pairrand:{c}:L{s}:cum:s2",
            ]
            if k != 15:
                out.append(f"set:{c}:L{s}:k{k}:cum:B")
        else:
            out += steer.expand_arms(t, NB)
    seen = set()
    return [x for x in out if not (x in seen or seen.add(x))]


def decoded(res):
    return {
        "text": res.text,
        "language": res.language,
        "avg_logprob": float(res.avg_logprob),
        "no_speech_prob": float(res.no_speech_prob),
        "compression_ratio": float(res.compression_ratio),
        "n_tokens": len(res.tokens),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tier", required=True, choices=steer.TIERS)
    ap.add_argument("--readout", required=True, choices=("token", "text"))
    ap.add_argument("--arms", required=True)
    ap.add_argument("--n-per-lang", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--batch-utts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="first N items")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    import torch
    import whisper

    torch.set_num_threads(a.threads)
    arms = [steer.parse_arm(t) for t in expand(a.arms)]
    arms.sort(key=lambda x: ORDER[x["kind"]])
    items = items_of(a.tier, a.n_per_lang)[a.shard :: a.n_shards]
    items = items[: a.limit] if a.limit else items
    out_p = paths.work(
        steer.SECTION,
        "whisper_decodes",
        f"{a.tier}_{a.readout}",
        f"shard{a.shard}of{a.n_shards}.jsonl",
    )
    done = {}
    if out_p.exists():
        done = {(r["utt"], r["arm"]): r for r in paths.read_jsonl(out_p)}

    def pending(it):
        return [
            x
            for x in arms
            if (it["utt"], x["tag"]) not in done
            and not (
                x["kind"] in ("set", "pair")
                and x["target"] == "C"
                and it["target_C"] is None
            )
        ]

    todo = sum(len(pending(it)) for it in items)
    print(f"whisper {a.tier}/{a.readout}: {len(items)} items, {todo} decodes")
    if not todo:
        return
    model = wm.load(device="cuda", encoder_only=False)
    cache = {}

    def bases_of(cons, b):
        if (cons, b) not in cache:
            cache[(cons, b)] = subspace.load("whisper", b, cons)
        return cache[(cons, b)]

    hooks = {b: edit.WindowEdit(m) for b, m in enumerate(wm.blocks(model))}
    with open(out_p, "a", encoding="utf-8") as fout:
        for g0 in range(0, len(items), a.batch_utts):
            states, rows = [], []
            with torch.no_grad():
                for it in items[g0 : g0 + a.batch_utts]:
                    pend = pending(it)
                    if not pend:
                        continue
                    wav, _ = ipapack.load(it)
                    n = wm.n_frames(len(wav))
                    mel = wm.window_mel(model, wav, "decision")
                    mine = {}
                    for x in pend:
                        partner = mine.get(x.get("partner")) or done.get(
                            (it["utt"], x.get("partner"))
                        )
                        edits = steer.arm_edits(x, it, bases_of, NB, partner)
                        try:
                            for b, (method, args) in edits.items():
                                hooks[b].n_valid = n
                                getattr(hooks[b], method)(*args)
                            feats = model.encoder(mel)
                            fired = {b: hooks[b].n_fired for b in edits}
                            disp = {str(b): hooks[b].disp for b in edits}
                        finally:
                            for h in hooks.values():
                                h.disarm()
                        if any(v != 1 for v in fired.values()):
                            raise SystemExit(f"{x['tag']}: fired {fired}.")
                        t = steer.target_of(x, it)
                        code = {it["target_B"]: it["code_B"]}
                        code[it["target_C"]] = it["code_C"]
                        row = {
                            "utt": it["utt"],
                            "tier": a.tier,
                            "readout": a.readout,
                            "arm": x["tag"],
                            "target": t,
                            "code": it["code"],
                            "target_code": code.get(t) if t else None,
                            "n_frames": n,
                            "blocks": sorted(edits),
                            "disp": disp,
                        }
                        mine[x["tag"]] = row
                        states.append(feats[0])
                        rows.append(row)
                if not rows:
                    continue
                F = torch.stack(states)
                _, probs = model.detect_language(F)
                for row, pr in zip(rows, probs, strict=True):
                    row["lang_probs"] = {c: float(pr[c]) for c in CODES}
                    top = max(pr, key=pr.get)
                    row["lang_top"] = {"code": top, "p": float(pr[top])}
                if a.readout == "text":
                    opts = whisper.DecodingOptions(language=None, **DECODE_OPTS)
                    for row, res in zip(
                        rows, whisper.decode(model, F, opts), strict=True
                    ):
                        row["free"] = decoded(res)
                    for code in sorted({r["code"] for r in rows}):
                        idx = [
                            i for i, r in enumerate(rows) if r["code"] == code
                        ]
                        opts = whisper.DecodingOptions(
                            language=code, **DECODE_OPTS
                        )
                        for i, res in zip(
                            idx,
                            whisper.decode(model, F[idx], opts),
                            strict=True,
                        ):
                            rows[i]["forced"] = decoded(res)
            for row in rows:
                row["batch"] = len(rows)
                done[(row["utt"], row["arm"])] = row
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            print(
                f"{min(g0 + a.batch_utts, len(items))}/{len(items)}", flush=True
            )


if __name__ == "__main__":
    main()
