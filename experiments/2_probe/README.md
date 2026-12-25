# 2. The language probe

A 16-class logistic regression reads, from one encoder frame, which of the 16
training languages the frame is in. It is fitted on monolingual IPAPack++
speech and then read on code-switched input, where each span is processed
alone (SEP) and inside the whole input (TOG). Models (`--model`): `powsm`,
`xeus` (PhoneticXeus), `whisper` (Whisper large-v3's encoder).

## Data

21,800 utterances, 1,000 train per language from Common Voice, an audiobook
corpus (MLS, LibriSpeech for English) and FLEURS where the language has them,
and 5,800 test utterances. Real speakers are disjoint between train and test
(2,389 and 1,112); FLEURS keeps its own speaker-disjoint split, and its
bootstrap unit is a voice cluster (`boot_key`). Every clip is scaled to
-23 dBFS RMS.

    python scripts/fetch_ipapack.py --check-remote   # every listed tar resolves
    python scripts/fetch_ipapack.py                  # 39 train tars + 14 FLEURS tars, about 116 GB downloaded

The fetch extracts only the listed utterances to
`$PI_DATA/ipapack/audio/<lang>/<utt>.flac` and checks each one's gain and
PCM hash against `metadata/ipapack_manifest.jsonl.gz`; each tar is deleted
after extraction unless `--keep`. `phonint/data/ipapack.py` reads the set.

The frames are fixed in `metadata/probe_frames_<model>.tsv.gz` (utterance,
frame, phone): at most 10 frames per utterance and 2 per phone, placed by the
model's CTC alignment of the reference; Whisper uses POWSM's frames at its own
20 ms rate. Up to 160,000 training frames.

## Scripts

    python experiments/2_probe/01_acts.py --model M        # GPU; or --shard I --nshard N, then --merge N
    python experiments/2_probe/02_fit.py --model M         # CPU, 8 workers x 4 BLAS threads
    python experiments/2_probe/03_layers.py --model M
    python experiments/2_probe/04_read_switchlingua.py --model M   # GPU
    python experiments/2_probe/05_score_switchlingua.py --model M
    python experiments/2_probe/06_read_spliced.py --model M        # GPU
    python experiments/2_probe/07_score_spliced.py --model M

`04` needs the SwitchLingua audio (`scripts/fetch_switchlingua.py`), `06` the
Spliced FLEURS clips (`scripts/build_spliced_fleurs.py`). Both read the probe
at the model's primary layer from `$PI_DATA/release/probes`.

The probe standardizes each dimension with the training frames' mean and
standard deviation and fits `LogisticRegression(C=1, max_iter=500)` (lbfgs,
multinomial). Where lbfgs runs long (the main fit's first layers: up to
300 iterations on the recognizers, the 500 cap on Whisper's first eight), the
fitted weights depend on the BLAS run in the last digits, and the main fit's
`prob` there moves by up to 0.002 between runs. Every other layer and every
leave-one-corpus-out fit refits bit for bit with the defaults (4 BLAS threads
per worker). The released probes (`scripts/fetch_release.py`) are the
weights the paper's readouts were made with; `02_fit.py` replaces them only
with `--save-probes`.

`phonint/probe.py` holds the fit and the stored probe:
`$PI_DATA/release/probes/<model>/<arm>/L<layer>.safetensors` (`W`, `b`,
`mean`, `scale`) with a JSON sidecar (`classes`, `layer`, `n_train`, seed).
`probe.load(model, layer)` returns a `Probe` with `proba(X)`.

## Metrics

- `prob`: the probe's mean softmax probability on the true language over test
  frames, averaged within each language and then over the 16 languages
  (chance 1/16; higher is better). `acc` is the argmax share, averaged the
  same way. Intervals (`*_ci_spk`, 95%, 2,000 draws) resample `boot_key`
  clusters within each language.
- `heldout_corpus`: each (language, corpus) test cell read by the probe
  fitted without that corpus (`loco_<corpus>`), averaged over cells, so
  neither the speakers nor the recording pipeline were seen.
  `chance` is the mean of 1/(classes in the fit).
- `prob_random_label`, `acc_random_label`: the same fit on one random
  language per utterance; `acc_uninformative`: accuracy on test frames whose
  phone is shared enough not to name a language (top language under half of
  the phone's train frames). `selectivity = acc_uninformative -
  acc_random_label`; the primary layer maximizes it (POWSM 8, PhoneticXeus
  17, Whisper 22). `saturation` is the first layer whose `prob` is within
  0.01 of the best.
- SwitchLingua (`05`): unit one frame inside a span (0.12 s inset) whose centre
  lies in a word. `p_own_sep` is the probability on the frame's own language
  with the span alone (padded with 1 s of its own audio), `p_own_tog` inside
  the whole recording, `delta` their difference (positive: the other language
  lowers the estimate). Intervals resample recordings (`ci_item`) or
  conversations (`ci_conversation`), 4,000 draws.
- Spliced FLEURS (`07`): unit one half (600). SEP is the half beside another
  voice of its own language, TOG beside the other language; a half's value is
  the mean probability on its own language over its word frames, `delta` the
  per-half SEP - TOG. Intervals resample clips (`ci_clip`) or voices
  (`ci_voice`, each half weighted by every voice its value depends on).

## Paper map

| paper | file | keys |
|---|---|---|
| `fig:probe`, recognizer panels; held-out score 0.99 at POWSM L8 and PhoneticXeus L17 (Section 3, `app:probe`) | `layers_{powsm,xeus}.json` | `per_layer[].prob`, `per_layer[].heldout_corpus.prob`, `saturation.layer`, `primary_layer` |
| `app:probe`, drop on an unseen corpus (0.011 POWSM, 0.066 PhoneticXeus) | `layers_{powsm,xeus}.json` | `prob - heldout_corpus.prob` at `primary_layer` |
| `app:exp_details`, 16,000 / 5,800 utterances, 2,389 / 1,112 speakers, 160,000 frames | `layers_<M>.json` | `counts` |
| `app:whisper`, held-out score 0.99 at L22 | `layers_whisper.json` | `per_layer[].prob` at `primary_layer` |
| `fig:probedelta`, SwitchLingua; `app:whisper` (0.89 alone, 0.61 whole, drop 0.28) | `switchlingua_<M>.json` | `p_own_sep`, `p_own_tog`, `delta` (`value`, `ci_item`) |
| `fig:probedelta`, Spliced FLEURS; `app:whisper` (drop 0.11) | `spliced_<M>.json` | `p_own_sep`, `p_own_tog`, `delta` (`value`, `ci_voice`) |
