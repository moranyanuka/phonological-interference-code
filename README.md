<h1 align="center">Phonological Interference in Multilingual Speech Models</h1>

<p align="center">
  <b>Moran Yanuka</b><sup>1</sup> &nbsp;&nbsp;
  <b>Raja Giryes</b><sup>1</sup> &nbsp;&nbsp;
  <b>Morris Alper</b><sup>2</sup>
  <br>
  <sup>1</sup>Tel Aviv University &nbsp;·&nbsp; <sup>2</sup>University of Miami
</p>

<p align="center"><b>ICLR 2027</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.11275"><img src="https://img.shields.io/badge/arXiv-2610.11275-b31b1b?logo=arxiv&logoColor=white" alt="arXiv 2610.11275"></a>
  <a href="https://moranyanuka.github.io/phonological-interference/"><img src="https://img.shields.io/badge/Project-Page-2a7f62?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIj48Y2lyY2xlIGN4PSIxMiIgY3k9IjEyIiByPSIxMCIvPjxwYXRoIGQ9Ik0yIDEyaDIwTTEyIDJhMTUgMTUgMCAwIDEgMCAyMGExNSAxNSAwIDAgMSAwLTIwIi8%2BPC9zdmc%2B" alt="Project page"></a>
</p>

<p align="center">
  <a href="#quickstart-wle-on-a-code-switched-clip">Quickstart</a> ·
  <a href="#results">Results</a> ·
  <a href="#other-languages">Other languages</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#data">Data</a> ·
  <a href="tts/README.md">TTS</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="(a) A phone recognizer hears French followed by the English word 'right'. Its language estimate blends French into the English span, and it writes the English r as the French one. (b) With windowed language estimation each position gets a local language estimate, and the English r is written correctly.">
</p>

Code for the paper [Phonological Interference in Multilingual Speech
Models](https://arxiv.org/abs/2610.11275). On code-switched input, multilingual phone recognizers
lose the phonemes one language has and the other lacks, replacing them with the other language's
phonemes (English [ɹ] written as French [ʁ]). On languages unseen in training, they similarly impose
the phonology of the training language they assign to the speech. A language estimate computed from
the whole input, linearly readable from a low-dimensional subspace of the encoder, drives this
interference. **Windowed language estimation (WLE)** replaces that subspace at each position with the
estimate from a short window around it, and removes much of the interference on code-switched input.

> **WLE works for the languages its basis was fitted on.** The released bases cover 16: English,
> French, German, Greek, Hindi, Hungarian, Italian, Georgian, Kinyarwanda, Korean, Polish, Spanish,
> Thai, Turkish, Vietnamese and Zulu. For speech in other languages, fit a new basis that includes
> them: see [Other languages](#other-languages).

The repository covers POWSM and PhoneticXeus, with Whisper large-v3's encoder as a further
instrument. The feature-conditioned TTS model of the paper is an optional module in [`tts/`](tts/).

## Quickstart: WLE on a code-switched clip

Needs Linux, [`uv`](https://docs.astral.sh/uv/), `ffmpeg` and, for the models, a CUDA 12 GPU; the
quickstart also runs on CPU with `--device cpu`. The recognizers download on first use.

```bash
git clone https://github.com/moranyanuka/phonological-interference-code.git
cd phonological-interference-code

uv venv -p 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements/core.txt --index-strategy unsafe-best-match
uv pip install --no-deps -e .

export PI_DATA=/path/to/data            # everything downloaded or written goes here
python scripts/fetch_release.py --spliced-fleurs   # language subspaces, probes, Spliced FLEURS
python examples/quickstart.py --model xeus         # or --model powsm
```

The clip switches from English ("... they were earth, water, air and fire") to German. The script
prints the full transcription of each half without and with WLE. Three of the English words, as
PhoneticXeus writes them:

| word | reference | without WLE | with WLE |
|---|---|---|---|
| they | ðeɪ | de | ðeɪ |
| earth | ə˞θ | œf | ə˞θ |
| water | wɔtə˞ | vatɐ̯ | wɔtɜ˞ |

With German in the same recording, the recognizer writes the English words with German sounds, such
as [v] for [w]; WLE brings the English ones back. This is a single clip: see [Results](#results) for
averages.

On your own audio:

```python
from phonint import audio, subspace, wle
from phonint.models import xeus

model = xeus.load("cuda")
bases = subspace.load_blocks("xeus")  # rank 15, blocks 14 to 18
wav, sr = audio.load("clip.wav")
with wle.WLE(xeus, model, bases) as w:  # 2 s windows
    print(" ".join(w.transcribe(wav, sr)))
```

`phonint.recall.score_span(gold, hyp, unshared, partner_inventory)` scores one span of any
language pair, and `phonint.recall.unshared_sets` derives the unshared phonemes of a pair from
reference counts.

## Results

Recall of the unshared phonemes, those only one of the two languages has (red), falls sharply when a
model processes both languages together (●, TOG) instead of each span separately (○, SEP; on Spliced
FLEURS, each half beside another in the same language). The remaining phonemes (grey) fall much less.

<p align="center">
  <img src="assets/interference.png" width="85%" alt="Recall of the worse span, separately and together, for unshared and shared phonemes, in the TTS, PhoneticXeus and POWSM, on SwitchLingua and Spliced FLEURS. Unshared phonemes lose 0.19 to 0.51; shared phonemes lose 0.02 to 0.17.">
</p>

WLE reduces this interference Δ, the drop in recall of the unshared phonemes (lower is better). The
same edit through a random subspace barely changes it:

| Δ | SwitchLingua, PhoneticXeus | SwitchLingua, POWSM | Spliced FLEURS, PhoneticXeus | Spliced FLEURS, POWSM |
|---|---|---|---|---|
| no repair | .507 | .448 | .186 | .459 |
| random subspace | .494 | .451 | .178 | .440 |
| **WLE** | **.214** | **.288** | **.047** | **.234** |

## Other languages

WLE works best when its basis was fitted on the languages in the recording. In the paper's tests, a
7-language basis that included both of them worked nearly as well as the full 16, while leaving both
out lost most of the benefit (`tab:langset`).

To cover other languages, fit a new basis on monolingual recordings labelled by language. You need no
transcripts and no training of the recognizer. Include the languages you need plus several others for
contrast (the smallest basis we tested has seven), and check the result on held-out code-switched
speech.

<details>
<summary>Code: fit a basis on your own recordings</summary>

```python
import numpy as np

from phonint import audio, subspace
from phonint.models import xeus

clips = {
    "sv": [...],
    "fi": [...],
    "en": [...],
}  # language -> monolingual audio files
model = xeus.load("cuda")
blocks = list(subspace.edited_blocks("xeus"))
rng = np.random.default_rng(0)
states, labels = {b: [] for b in blocks}, []
for lang, files in clips.items():
    for f in files:
        out = xeus.encode(model, *audio.load(f), layers=blocks)
        speech = np.flatnonzero(out["ctc"].argmax(1) != xeus.BLANK_ID)
        keep = rng.permutation(speech)[:10]  # 10 frames per recording
        for i, b in enumerate(blocks):
            states[b].append(out["H"][i, keep])
        labels += [lang] * len(keep)

for b in blocks:
    fit = subspace.fit_whitened(np.concatenate(states[b]), labels, list(clips))
    subspace.save(subspace.basis_path("xeus", b, root="my_basis"), fit)
# k is at most the number of languages minus one
bases = subspace.load_blocks("xeus", k=len(clips) - 1, root="my_basis")
```

Pass `bases` to `wle.WLE` as in the quickstart.

</details>

The released bases were fitted with
[`01_fit_bases.py`](experiments/3_subspace/01_fit_bases.py).

## Reproducing the paper

[`REPRODUCE.md`](REPRODUCE.md) maps each figure, table and number in the paper to its script and
output. The outputs ship with the repository, so the figures draw from a fresh clone. To rerun the
rest:

- **On CPU, from the stored model outputs:** `python scripts/fetch_release.py --decodes` (1.6 GB),
  then the scoring and table scripts.
- **On a GPU, from the audio:** fetch the [data](#data), then run the numbered scripts in each
  directory of [`experiments/`](experiments) in order.

## Data

| data | how | licence |
|---|---|---|
| SwitchLingua, 288 recordings (English with French, Spanish, German, Italian, Hindi, Korean) | accept the terms of `Shelton1013/SwitchLingua_audio` on Hugging Face, then `python scripts/fetch_switchlingua.py`; item metadata, IPA and boundaries ship in `metadata/` | CC-BY-NC-4.0 |
| Spliced FLEURS, 300 clips in 30 ordered pairs of six languages | `python scripts/build_spliced_fleurs.py` (from `google/fleurs`, about 2 min) or `fetch_release.py --spliced-fleurs` | CC-BY-4.0 |
| IPAPack++ subset, 21,800 utterances in 16 languages (probe, subspace, steering) | `python scripts/fetch_ipapack.py` (about 116 GB of source archives, of which the listed utterances are kept) | CC-BY-4.0 |
| Language subspaces and probes | `python scripts/fetch_release.py` | CC-BY-4.0 |

## Citation

```bibtex
@misc{yanuka2026phonological,
  title         = {Phonological Interference in Multilingual Speech Models},
  author        = {Moran Yanuka and Raja Giryes and Morris Alper},
  year          = {2026},
  eprint        = {2610.11275},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2610.11275}
}
```

## Licence

Code: Apache-2.0 (`LICENSE`). Models and data keep their own licences (`THIRD_PARTY.md`).
