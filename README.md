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
  <a href="#what-this-reproduces">Reproducing the paper</a> ·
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

WLE edits only the directions that separate the languages its basis was fitted on, so the basis
should include every language in the recording. In the paper's test on SwitchLingua (`tab:langset`),
as a share of the 2 s sliding window's reduction in interference:

| basis | PhoneticXeus | POWSM |
|---|---|---|
| all 16 languages (released) | .96 | .54 |
| 7 languages, including both in the recording | .88 | .52 |
| 15 languages, one of the two missing | .83–.94 | .43–.53 |
| 14 languages, both missing | .24–.34 | .00–.05 |
| 9 languages, none of them in the test set | .03 | −.04 |

A new basis needs only monolingual recordings labelled by language, with no transcripts and no
training of the recognizer. Fit it on all its languages together: the ones you need, plus others for
contrast (the smallest basis tested has seven).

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
bases = subspace.load_blocks("xeus", k=len(clips) - 1, root="my_basis")
```

Pass `bases` to `wle.WLE` as above. The rank `k` is at most the number of languages minus one. The
released bases use 1,000 recordings and 10,000 frames per language, balanced across languages, with
frames placed by aligning the reference transcript
([`experiments/3_subspace/01_fit_bases.py`](experiments/3_subspace/01_fit_bases.py)). Check a new
basis on held-out code-switched speech before relying on it.

## What this reproduces

| paper | directory |
|---|---|
| Interference on SwitchLingua and Spliced FLEURS (`fig:bleed`, `tab:bleeding-detail`, `tab:threecond`, `tab:unsharedfull`); the language-tag oracle (`tab:powsmtag`); the same-phoneme control (`tab:samephoneme`); substitution distance (`tab:subdistance`) | [`experiments/1_interference`](experiments/1_interference) |
| The language probe by layer (`fig:probe`) and its readout alone and in context (`fig:probedelta`), for POWSM, PhoneticXeus and Whisper | [`experiments/2_probe`](experiments/2_probe) |
| The language subspace, steering and its controls (`fig:steer`, `tab:steering-detail`, `fig:sweeps`); Whisper steering and WER (`tab:whisper-steer`, `tab:whisper-wer`) | [`experiments/3_subspace`](experiments/3_subspace) |
| WLE, the sliding window, the random subspace and the known-language oracle (`tab:repair`, `tab:repair-detail`, `tab:oracle`), window width (`tab:width`), language subsets (`tab:langset`), examples (`tab:wle-examples`) | [`experiments/4_wle`](experiments/4_wle) |
| Figures and LaTeX tables | [`figures`](figures) |

[`REPRODUCE.md`](REPRODUCE.md) maps each reported number to the script and output key behind it.
Each experiment directory has numbered scripts and a README; its `results/` holds the outputs the
paper reports, so the figures draw from a fresh clone. There are two ways to rerun the rest:

- **From the stored model outputs, on CPU.** `python scripts/fetch_release.py --decodes` (1.6 GB)
  downloads them, and every scoring, bootstrap, table and figure stage runs from there, for example:

  ```bash
  python figures/fig_bleed.py
  python experiments/1_interference/03_score_switchlingua.py --model xeus
  python experiments/4_wle/06_tables.py
  ```

- **From the audio, on a GPU.** Fetch the [data](#data), then run each directory's scripts in order.

## Data

| data | how | licence |
|---|---|---|
| SwitchLingua, 288 recordings (English with French, Spanish, German, Italian, Hindi, Korean) | accept the terms of `Shelton1013/SwitchLingua_audio` on Hugging Face, then `python scripts/fetch_switchlingua.py`; item metadata, IPA and boundaries ship in `metadata/` | CC-BY-NC-4.0 |
| Spliced FLEURS, 300 clips in 30 ordered pairs of six languages | `python scripts/build_spliced_fleurs.py` (from `google/fleurs`, about 2 min) or `fetch_release.py --spliced-fleurs` | CC-BY-4.0 |
| IPAPack++ subset, 21,800 utterances in 16 languages (probe, subspace, steering) | `python scripts/fetch_ipapack.py` (about 116 GB of source archives, of which the listed utterances are kept) | CC-BY-4.0 |
| Language subspaces and probes | `python scripts/fetch_release.py` | CC-BY-4.0 |

## Layout

```
phonint/          library: models (POWSM, PhoneticXeus, Whisper), recall and interference,
                  probe, subspace, edit hooks, WLE, data loaders, bootstrap
scripts/          fetch and build the data
experiments/      one directory per paper section
figures/          figure and table scripts
assets/           images of this page
metadata/         item lists, references, cut tables, manifests
examples/         quickstart
tests/            unit and hygiene tests (pytest)
tts/              optional TTS module, own environment
```

Models are pinned to fixed Hugging Face revisions (`phonint/models/`). `requirements/core.lock`
records the exact environment the outputs were verified in (Python 3.12, CUDA 12.4).

## TTS (optional)

The paper also measures interference in a CosyVoice3 model conditioned on PanPhon features of IPA.
[`tts/`](tts/README.md) holds its inference code, with its own environment; the core library never
imports it. The TTS rows of the mixed figures and tables are read from its tracked results.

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
