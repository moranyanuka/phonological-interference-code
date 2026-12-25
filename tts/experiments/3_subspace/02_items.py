"""Builds the steering items and unshared sets in the TTS's input convention.

Usage:
  python tts/experiments/3_subspace/02_items.py

The reference of an utterance is what the TTS is given: the phonemes of its
IPA (``2_probe/metadata/probe_text.jsonl.gz``, which leaves out the utterances
the TTS was trained on) under ``features.ipa_to_features(ipa, language=<lang>)``
(German ʀ is read as ʁ, as in training). Unshared sets are derived from the
16,000 training utterances' references by the rule of `steering`.

Items are the utterances of ``targets.jsonl`` (held-out utterances, each with a
target language B and a control C), less those the TTS was trained on and
those with no position unshared against B; C is dropped when no position is
unshared against it.

Writes ``work/tts/3_subspace/{items.jsonl,unshared_sets.json}``.
"""

import argparse
import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from phonint_tts import features
from phonint_tts import paths as tts_paths
from phonint_tts import readout
from phonint_tts import steering

from phonint import paths
from phonint.data import ipapack

SECTION = "3_subspace"
HERE = pathlib.Path(__file__).resolve().parent


def ref_phones(text, lang):
    ph, _ = features.ipa_to_features(text, language=lang)
    if not ph:
        raise SystemExit(f"{text!r} gives no phonemes")
    return list(ph)


def n_unshared(ph, unshared):
    return sum(1 for p in ph if steering.fold(p) in unshared)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--targets", default=str(HERE / "targets.jsonl"))
    a = ap.parse_args()

    text = readout.probe_texts()
    train = ipapack.rows(split="train")
    counts = {L: collections.Counter() for L in steering.LANGS}
    for r in train:
        for p in ref_phones(text[r["utt"]], r["lang"]):
            counts[r["lang"]][steering.fold(p)] += 1
    un = steering.unshared_sets(counts)
    inv = {L: sorted(counts[L]) for L in steering.LANGS}

    rows, drop = [], collections.Counter()
    for t in paths.read_jsonl(a.targets):
        x = text.get(t["utt"])
        if x is None:
            drop["tts_trained"] += 1
            continue
        A, B, C = t["lang"], t["target_B"], t["target_C"]
        ph = ref_phones(x, A)
        nB = n_unshared(ph, un[steering.pair(A, B)])
        if not nB:
            drop["nothing_unshared_vs_B"] += 1
            continue
        nC = n_unshared(ph, un[steering.pair(A, C)]) if C else 0
        if C and not nC:
            drop["control_dropped"] += 1
        rows.append(
            {
                "utt": t["utt"],
                "lang": A,
                "target_B": B,
                "target_C": C if nC else None,
                "phones": " ".join(ph),
                "n_phones": len(ph),
                "tts_text": x,
                "n_unshared_B": nB,
                "n_unshared_C": nC or None,
            }
        )
    paths.write_json(
        tts_paths.work(SECTION, "unshared_sets.json"),
        {
            "rule": f"at least {steering.MIN_COUNT} in A's training "
            "references, none in B's",
            "n_train_utts": len(train),
            "counts": {L: dict(sorted(counts[L].items())) for L in counts},
            "inv": inv,
            "unshared": {k: sorted(v) for k, v in un.items()},
        },
    )
    p = paths.write_jsonl(tts_paths.work(SECTION, "items.jsonl"), rows)
    n_ex = sum(1 for r in rows if r["target_B"] in steering.EXCLUDED)
    print(
        f"{len(rows)} items ({len(rows) - n_ex} headline, {n_ex} with an "
        f"excluded target); dropped {dict(drop)} -> {p}"
    )


if __name__ == "__main__":
    main()
