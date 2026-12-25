# 1. Phonological interference on code-switched input

Each recognizer transcribes every span of a code-switched input alone (SEP) and
the whole input (TOG), each span read off the whole transcript by alignment. Per
input, `r_min` is the unshared-phoneme recall of the worse span (higher is
better; `phonint/recall.py` defines the tiers and readings), and the
interference is the paired drop `Δ = r_min(SEP) − r_min(TOG)`, averaged over
inputs, with a 95% bootstrap interval over inputs (10,000 draws). `Δ/r_SEP` is
the mean drop over the mean SEP level. The shared tier (exact match on every
other reference position) is the control: an untargeted loss would move both
tiers alike.

Models (`--model`): `xeus` (PhoneticXeus), `powsm` (POWSM, greedy CTC head),
`powsm_att` (POWSM attention decoder under `<unk>`), `powsm_atttag` (attention
decoder under each span's own language tag).

## SwitchLingua (288 recordings)

- `01_cut_switchlingua.py`: cuts each recording into its language spans.
- `02_decode_switchlingua.py --model M`: transcribes spans alone and whole
  recordings (GPU).
- `03_score_switchlingua.py --model M` → `results/switchlingua_<M>.json`.

## Spliced FLEURS (300 clips)

Two FLEURS test halves of 3 to 5 s joined at the speech, all 30 ordered pairs of
en, de, es, hi, it, ko (`phonint/data/spliced_fleurs.py`). Each half is
processed alone (`sep`), beside a half of another voice and sentence in its own
language (`same`) and beside the other language (`tog`). The paper's SEP on this
set is `same`, so the paper's Δ is `same → tog`: the splice, the speaker change
and the length are matched and only the language differs.

    python scripts/build_spliced_fleurs.py               # audio, about 2 min with the download
    python experiments/1_interference/04_decode_spliced.py --model M    # GPU, 1,500 inputs
    python experiments/1_interference/05_score_spliced.py --model M

`results/spliced_<M>.json`: `levels.<sep|same|tog>`, `compare.same_to_tog`
(Δ `lenient`, `lenient_rel`, Δ_exact `strict`, `shared`, `shared_rel`,
`specificity` = Δ_exact − shared Δ per clip), `compare.sep_to_tog`,
`compare.sep_to_same`, `unshared` (each pair's unshared phonemes with
reference counts), `per_clip`. Scored on the clips with r_min in all three cells
(282; 274 for `powsm_att`, whose empty whole-clip decodes are listed in
`empty_whole_decodes`).

## Language-tag oracle

`06_tag_oracle.py` → `results/tag_oracle.json`: Δ under `<unk>` and under each
span's own tag on the units both decodes measure, and the paired
`tag_effect = Δ(<unk>) − Δ(own tag)` (positive: the tag lowers interference).
Needs the `powsm_att` and `powsm_atttag` results of both sets.

## Substitution distance

`07_substitution_distance.py` → `results/substitution_distance_<set>.json`:
the PanPhon weighted feature distance from a lost unshared phoneme to the other
language's phoneme that replaced it, over the substitutions the other language
adds (`same → tog`; SwitchLingua SEP → TOG), against the distance to the other
language's closest phoneme, and the share that went to it. Bootstrap over clips
or conversations (2,000 draws).

## The same phoneme next to different languages

    python experiments/1_interference/08_samephoneme_positions.py --set spliced
    python experiments/1_interference/08_samephoneme_positions.py --set steer
    python experiments/1_interference/09_samephoneme_fit.py

A phoneme is unshared or shared depending on the other language (English /ɪ/
next to Spanish or German). `08` writes every reference position with its
phoneme, tier and exact-match outcome before and after the other language:
Spliced FLEURS `same → tog`, and the steering experiment of `3_subspace`
(unedited → edited toward B, test tier). It reads the stored decodes and, for
the TTS, the transcripts under `work/tts` (four seeds per input). `09` fits a
logistic regression per model and set, with a baseline and a drop per
phoneme of each language and per ordered pair, and γ, the extra fall in the
log-odds of recall when the other language lacks the phoneme (0 if the drop
depends only on the phoneme). Only the phonemes that are unshared next to
some languages and shared next to others identify γ (`n_flipping_types`).
Interval: 95% bootstrap over clips (1,000 draws), speaker groups (recognizer
steering) or utterances (TTS steering, 400 draws), refit on every draw.

## Example transcripts

`10_example_transcripts.py` → `results/example_transcripts.json`:
PhoneticXeus's SEP and TOG transcripts of the two spans drawn in
`fig:examples` (SwitchLingua `fr_8_0`, English span; Spliced FLEURS
`es__german__02`, half b, `same` and `tog`), with the span's reference.
Needs the `xeus` decodes of both sets. `figures/fig_examples.py` draws it.

## Paper map

| paper | file | keys |
|---|---|---|
| `fig:bleed`, SwitchLingua rows; Table `tab:bleeding-detail` (a) | `switchlingua_<M>.json` | `levels.{sep,tog}`, `compare.*` |
| `fig:bleed`, Spliced FLEURS rows; Table `tab:bleeding-detail` (b) | `spliced_<M>.json` | `levels.{same,tog}.{lenient,shared}`, `compare.same_to_tog.{lenient,lenient_rel,strict,shared,shared_rel}` |
| Table `tab:threecond` | `spliced_<M>.json` | `levels.{sep,same,tog}.lenient`, `compare.{sep_to_tog,same_to_tog}.lenient` |
| Table `tab:unsharedfull`, Spliced FLEURS block | `spliced_xeus.json` | `unshared` |
| `fig:examples` | `example_transcripts.json` | `examples[].{gold,sep,tog}` |
| Table `tab:powsmtag` | `tag_oracle.json` | `<set>.delta.<M>`, `<set>.tag_effect` |
| Table `tab:subdistance` | `substitution_distance_<set>.json` | `models.<M>.all.{added_distance,nearest_distance,share_nearest}` |
| Table `tab:samephoneme`, its paragraph and `app:samephoneme` (56; 262 to 300) | `samephoneme.json` | `sets.<spliced\|steer>.<M>.{gamma,odds_ratio,n_flipping_types}` |
