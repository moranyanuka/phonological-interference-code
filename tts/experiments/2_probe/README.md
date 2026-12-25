# TTS language probe

The recognizers' language probe (`experiments/2_probe`), fitted and read on the
TTS model's LM at the rows that emit speech tokens. It feeds the TTS panel of
fig:probe and the TTS rows of fig:probedelta, and the TTS half-by-half join of
the probe drop to the recall drop.

**Fit.** Each probe utterance is given to the model as its IPA
(`metadata/probe_text.jsonl.gz`; utterances the TTS was trained on are left
out of the test split), with its own speech tokens teacher-forced: CosyVoice3's
tokenizer on the same -23 dBFS clip the recognizers read. Ten emit rows per
utterance, every layer. The fit, its arms (main and leave-one-corpus-out), the
random-label control and the bootstrap are the recognizers' own; the primary
layer is block 7.

**Readout.** The block 7 probe at every emit row of the TTS generations, seeds
0 to 3. A half's value in a cell is the mean probability on its own language
over the rows inside it (0.12 s margin at both ends; chance 1/16), averaged
over seeds. A two-language generation is split at the forced aligner's cut on
its audio (`metadata/cuts_<set>.json`).

| set | SEP | TOG |
|---|---|---|
| SwitchLingua (576 spans) | the span generated alone | the whole sentence |
| Spliced FLEURS (600 halves) | beside another sentence of its own language | beside the other language |

`delta` is the per-unit SEP - TOG. Spliced FLEURS also reports the half
generated alone (`p_own_alone`).

## Run

From the repository root, in the TTS environment unless noted, `PI_DATA` set:

```bash
python tts/experiments/2_probe/01_tokens.py                       # CPU
CUDA_VISIBLE_DEVICES=0 python tts/experiments/2_probe/02_acts.py   # GPU
<core env>/python tts/experiments/2_probe/03_fit.py                # CPU
CUDA_VISIBLE_DEVICES=0 python tts/experiments/2_probe/04_read.py --set switchlingua
CUDA_VISIBLE_DEVICES=0 python tts/experiments/2_probe/04_read.py --set spliced
<core env>/python tts/experiments/2_probe/05_score_switchlingua.py
<core env>/python tts/experiments/2_probe/06_score_spliced.py
```

`03_fit.py` runs `experiments/2_probe/02_fit.py` and `03_layers.py` and needs
the core environment (scikit-learn). `04_read.py` reads the generations of
`../1_interference` (`01_render_switchlingua.py --arms base,lmspan` and
`05_render_spliced.py`), so run those first. `06_score_spliced.py` reads the
TTS recall of `../1_interference/results/spliced_tts.json`. `02_acts.py` and
`04_read.py` take shards (`--shards 0-7`, `--shard i/n`) to spread over GPUs.

## Results

| file | keys | paper |
|---|---|---|
| `results/layers_cv3.json` | `per_layer[].prob`, `prob_ci_spk`, `heldout_corpus.prob`, `prob_random_label`, `saturation`, `primary_layer` | fig:probe, TTS panel |
| `results/switchlingua_cv3.json` | `p_own_sep`, `p_own_tog`, `delta` (`value`, `ci_item`, `ci_conversation`) | fig:probedelta, SwitchLingua |
| `results/spliced_cv3.json` | `p_own_sep`, `p_own_tog`, `delta` (`value`, `ci_clip`), `p_own_alone` | fig:probedelta, Spliced FLEURS |
| `results/spliced_cv3.json` | `join.rho_pooled`, `join.rho_within_pair_position`, `join.by_probe_tercile` | the TTS join of probe drop to recall drop |
