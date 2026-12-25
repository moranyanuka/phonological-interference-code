# 4. Windowed language estimation in the TTS

The TTS generates a SwitchLingua sentence chunk by chunk, each chunk from the
phonemes up to its end and every speech token before it. Before an edited
chunk, a target state is computed, and at every decode step of the chunk the
coordinates of blocks 14 to 22 in the TTS's whitened language subspace (rank
15, `$PI_DATA/release/bases/cv3/whitened_L<b>`) are set to the target's:
`h ← h − ((h − c) B) Aᵀ`. Chunk 0 is never edited.

| arm | chunks | target `c` | row of `tab:repair` (TTS) |
|---|---|---|---|
| `base` | the whole sentence (`1_interference`) | none | No intervention |
| `chunks_fixed` | about 12 phonemes, at word boundaries | none | In chunks, no edit |
| `wle_fixed` | about 12 phonemes | mean state of about 24 phonemes around the chunk, generated alone | WLE, fixed window |
| `wle_fixed_random` | as `wle_fixed` | as `wle_fixed`, through a random rank-15 basis | WLE, fixed window, random subspace |
| `chunks_span` | the language spans | none | Span by span, no edit |
| `wle_span` | the language spans | mean state of the chunk's own phonemes, generated alone | WLE, span window |
| `wle_span_random` | as `wle_span` | as `wle_span`, through a random rank-15 basis | WLE, span window, random subspace |
| `oracle` | the language spans | fitted centroid of the span's known language | Oracle (known span language) |
| `oracle_random` | as `oracle` | as `oracle`, through a random rank-15 basis | Oracle, random subspace |

A window is generated on its own random stream, so the main generation's
draws do not change. Interference is measured as in `1_interference`: each
TOG generation is aligned, cut at the language boundary and each span
transcribed alone; SEP is `lmspan`; `Δ = r_min(SEP) − r_min(TOG)`, lenient
recall of the unshared phonemes, seeds 0 to 3 averaged per span.

## Pipeline

| step | script | env |
|---|---|---|
| generate | `01_render_switchlingua.py` | tts, GPU |
| align | `../1_interference/02_align_switchlingua.py --arms <arms>` | align-qwen, GPU |
| cut + transcribe | `../1_interference/03_transcribe_switchlingua.py --arms <arms>` | Xeus, GPU |
| score | `04_score_switchlingua.py` | core, CPU |

`01` writes `$PI_DATA/work/tts/switchlingua/<arm>/tokens/*.jsonl` (tokens and
per-chunk records: plan, token counts, and for a window target what it reads
as) and `audio/`.

## Results (what the paper reads)

`results/switchlingua_tts.json`, the TTS rows of `tab:repair` and
`tab:repair-detail` and the appendix contrasts:

- `sep`: SEP levels (as `levels.sep` in `1_interference`).
- `arms.<arm>.levels` and `arms.<arm>.compare`: TOG levels of the arm and its
  Δ against SEP (`lenient`, `lenient_rel`, `strict`, `shared`, `shared_rel`,
  `shared_base`, `shared_base_rel`; each `{value, ci, n}`). Lower Δ is less
  interference; `base` is the unedited reference and each `*_random` arm the
  null for its edit.
- `contrasts.<a>-<b>.{value, ci, n}`: paired per sentence, `Δ(a) − Δ(b)`,
  lenient, on the sentences scored in SEP, `a` and `b` (negative: `a` leaves
  less interference).
- `reads_as.<wle_span|wle_fixed>.<14|22>.<pure|straddling>.{share, n_chunks}`: of
  the edited chunks inside one language, the share whose target is nearest
  that language's centroid in the subspace, at blocks 14 and 22, split by
  whether the target's window lies inside one language (`pure`) or crosses
  the switch. Chance is 1/16.
