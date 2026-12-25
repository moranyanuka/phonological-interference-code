"""Selects the steering items Whisper can name the language of.

Usage:
  python experiments/3_subspace/10_whisper_steer_items.py

Keeps the items of ``04_items.py`` whose language A and target B both have a
Whisper language token (none exists for Kinyarwanda or Zulu); a third language
C without a token is dropped from its item. Targets are never reassigned.
Each row gains Whisper's codes and the reference spelling from
``metadata/whisper_steer_text.json``. Writes
``work/subspace/whisper_items.jsonl``.
"""

import collections
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from phonint import paths
from phonint import steer

CODE = {
    "English": "en",
    "el_gr": "el",
    "es": "es",
    "fr": "fr",
    "german": "de",
    "hi_in": "hi",
    "hu_hu": "hu",
    "italian": "it",
    "ka_ge": "ka",
    "ko_kr": "ko",
    "pl_pl": "pl",
    "th": "th",
    "tr": "tr",
    "vi_vn": "vi",
}


def main():
    text = paths.read_json(paths.METADATA / "whisper_steer_text.json")["text"]
    keep = []
    for it in steer.load_items():
        if it["lang"] not in CODE or it["target_B"] not in CODE:
            continue
        it = dict(it)
        if it["target_C"] not in CODE:
            it["target_C"], it["n_marked_C"] = None, None
        it["code"], it["code_B"] = CODE[it["lang"]], CODE[it["target_B"]]
        it["code_C"] = CODE[it["target_C"]] if it["target_C"] else None
        it["text"] = text[it["utt"]]
        keep.append(it)
    paths.write_jsonl(paths.work(steer.SECTION, "whisper_items.jsonl"), keep)
    print(dict(collections.Counter(it["tier"] for it in keep)))


if __name__ == "__main__":
    main()
