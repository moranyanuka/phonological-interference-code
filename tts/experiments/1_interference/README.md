# 1. Interference in the TTS

The TTS generates each code-switched input twice: with both languages in one
input (TOG) and with each language span alone (SEP). Each span of a TOG
generation is cut out at the language boundary and transcribed alone by
PhoneticXeus, as is each SEP generation. A span's recall is the share of its
reference phonemes unshared with the partner language that the transcript
keeps (`phonint.recall`, lenient reading), averaged over seeds 0 to 3; `r_min`
is the recall of the worse span of a sentence, and the interference is
`Δ = r_min(SEP) − r_min(TOG)` (higher means more is lost; 0 is no
interference). Intervals are 95% bootstrap intervals over sentences or clips.

## Pipeline

Environments: `tts` (generation), `align-qwen` and `align-mms`
(`tts/requirements-align.txt`), and any environment with PhoneticXeus for
the transcription (`phonint.models.xeus`).

SwitchLingua (288 sentences, one switch each):

| step | script | env | writes (`$PI_DATA/work/tts/switchlingua/<arm>/`) |
|---|---|---|---|
| generate | `01_render_switchlingua.py` (`base` = TOG, `lmspan` = SEP) | tts, GPU | `tokens/*.jsonl`, `audio/` |
| align | `02_align_switchlingua.py` | align-qwen, GPU | `align.jsonl` |
| cut + transcribe | `03_transcribe_switchlingua.py` | Xeus, GPU | `split/`, `spans.jsonl` |
| score | `04_score_switchlingua.py` | core, CPU | `results/switchlingua_tts.json` |

`02` and `03` also serve the repair arms of `4_wle` (`--arms`).
`align_words.json` holds the Latin transliteration of the Hindi sentences
that the aligner reads in place of Devanagari.

Spliced FLEURS (300 clips; cells SEP, SAME, TOG; prompt voice v0):

| step | script | env | writes (`$PI_DATA/work/tts/spliced/`) |
|---|---|---|---|
| generate | `05_render_spliced.py` | tts, GPU | `tokens/*.jsonl`, `renders/` |
| align | `06_align_spliced.py --aligner mms` and `--aligner qwen3` | align-mms / align-qwen, GPU | `align_<aligner>.jsonl` |
| cut + transcribe | `07_transcribe_spliced.py` | Xeus, GPU | `cut/`, `transcripts.jsonl` |
| score | `08_score_spliced.py` | core, CPU | `results/spliced_tts.json` |

The vocoder's output depends on the CPU thread count: `05` pins it to 2
threads, the setting of the stored Spliced FLEURS generations. The stored
SwitchLingua generations were vocoded at the default thread count; the speech
tokens do not depend on it.

## Results (what the paper reads)

`results/switchlingua_tts.json`, the TTS row of `fig:bleed` and `tab:bleeding-detail`
(SwitchLingua):

- `levels.<sep|tog>.<lenient|strict|shared|shared_base>.{value, ci}`: mean
  `r_min`; `strict` counts exact matches only; `shared` is the recall of the
  phonemes the two languages share (the control tier); `shared_base` is the
  same with a substitution of the same base phoneme kept (the shared drop the
  paper quotes).
- `levels.<sep|tog>.outcomes.<exact|partner_sub|neutral_sub|deleted>`: what
  became of the unshared reference phonemes.
- `compare.<lenient|lenient_rel|strict|shared|shared_rel|shared_base|shared_base_rel>.{value, ci, n}`:
  Δ, Δ/r_min(SEP) (`_rel`), on the sentences scored in both conditions.

`results/spliced_tts.json`, the TTS row of the spliced block of `fig:bleed`
and of `tab:threecond`:

- `levels.<sep|same|tog>.<lenient|strict|shared|outcomes|n>`, on the clips
  with `r_min` in all three cells (`n_scored` of `n_clips`).
- `compare.same_to_tog` (the paper's Δ on this set: SAME is the baseline),
  `compare.sep_to_tog`, `compare.sep_to_same`, each with `lenient`,
  `lenient_rel`, `strict`, `shared`, `shared_rel`.
- `per_clip.<clip>.<cell>.{joint, recall.{a, b}}`: each clip's `r_min` and
  its two halves' recall.
