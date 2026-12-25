# Reproducing the paper's numbers

Each row names the script that writes a number, the output file and its key. Paths are relative to
the repository root; `R1` = `experiments/1_interference/results`, `R2` = `experiments/2_probe/results`,
`R3` = `experiments/3_subspace/results`, `R4` = `experiments/4_wle/results`, and `T1`–`T4` the same
directories under `tts/experiments/`. `<M>` is `xeus`, `powsm` (CTC head), `powsm_att` (attention
decoder) or `powsm_atttag` (attention decoder under each span's language tag).

In output keys, `marked` names the unshared phonemes and `unmarked` the shared ones.

"Exact" means the output was checked equal to the values behind the paper, every float and every
seeded interval, by rerunning the CPU stage from the stored decodes or activations. GPU stages were
checked on subsets against the stored decodes (see the end of this file).

Models are pinned to fixed Hugging Face revisions (`phonint/models/`). `requirements/core.lock`
records the exact environment the outputs were verified in (Python 3.12, CUDA 12.4).

## 1. Interference

| paper | script | output → key | check |
|---|---|---|---|
| `fig:bleed`, `tab:bleeding-detail` (a): SwitchLingua levels, Δ, Δ/r_SEP, Δ_exact, shared Δ; the Ratio column is Δ_exact / shared Δ; the share of exact-match losses replaced by the other language (65% TTS, 70% PhoneticXeus, 78% POWSM CTC) is the rise in `levels.<cond>.outcomes.partner_sub` from SEP to TOG over the fall in `outcomes.exact` | `1_interference/03_score_switchlingua.py --model <M>` | `R1/switchlingua_<M>.json` → `levels.{sep,tog}`, `compare.{lenient,lenient_rel,strict,shared,shared_rel}` | exact, 4 models |
| same, Spliced FLEURS (Δ = same → tog) and `tab:threecond` | `1_interference/05_score_spliced.py --model <M>` | `R1/spliced_<M>.json` → `levels.{sep,same,tog}`, `compare.{same_to_tog,sep_to_tog}` | exact, 4 models |
| `tab:unsharedfull` | `figures/fig_unshared.py` | Spliced FLEURS: `R1/spliced_xeus.json` → `unshared`; SwitchLingua: `phonint.data.switchlingua.unshared()` on `metadata/switchlingua_v2.json` | byte-identical |
| `tab:powsmtag` | `1_interference/06_tag_oracle.py` | `R1/tag_oracle.json` → `<set>.delta.<M>`, `<set>.tag_effect` | exact |
| `tab:subdistance` | `1_interference/07_substitution_distance.py`; TTS rows `tts/experiments/1_interference/09_substitution_distance.py` | `R1/substitution_distance_<set>.json` → `models.<M>.all.{added_distance,nearest_distance,share_nearest}`; `T1/substitution_distance_tts.json` → `<set>.tts.all.*` | exact |
| `tab:samephoneme` (γ, odds ratio, 56; 262 to 300) | `1_interference/08_samephoneme_positions.py`, `09_samephoneme_fit.py` | `R1/samephoneme.json` → `sets.<spliced\|steer>.<M>.{gamma,odds_ratio,n_flipping_types}` | at printed precision (see Notes) |
| TTS rows of the above | `tts/experiments/1_interference/04_score_switchlingua.py`, `08_score_spliced.py` | `T1/{switchlingua,spliced}_tts.json` (same keys) | exact |

## 2. Probe

| paper | script | output → key | check |
|---|---|---|---|
| `fig:probe`; held-out score at POWSM L8, PhoneticXeus L17, Whisper L22; drop on an unseen corpus; saturation | `2_probe/02_fit.py`, `03_layers.py` | `R2/layers_<M>.json` → `per_layer[].prob`, `per_layer[].heldout_corpus.prob`, `saturation`, `primary_layer` | every quoted number exact (see Notes) |
| corpus sizes (16,000 / 5,800 utterances, 2,389 / 1,112 speakers, 160,000 frames) | `03_layers.py` | `R2/layers_<M>.json` → `counts` | exact |
| `fig:probedelta`, SwitchLingua | `2_probe/05_score_switchlingua.py` | `R2/switchlingua_<M>.json` → `p_own_sep`, `p_own_tog`, `delta` | exact, 3 models |
| `fig:probedelta`, Spliced FLEURS | `2_probe/07_score_spliced.py` | `R2/spliced_<M>.json` → `p_own_sep` (the same-language cell), `p_own_tog`, `delta` | exact, 3 models |
| TTS panel and rows | `tts/experiments/2_probe/03_fit.py`, `05_score_switchlingua.py`, `06_score_spliced.py` | `T2/{layers,switchlingua,spliced}_cv3.json` | readouts exact; layers see Notes |

## 3. Subspace and steering

| paper | script | output → key | check |
|---|---|---|---|
| bases (Σ_w, V, A, B, centroids) | `3_subspace/01_fit_bases.py` | `$PI_DATA/release/bases/<M>/<whitened\|raw>_L<b>.safetensors` | 120/120 bit-identical |
| `fig:steer`, `tab:steering-detail` (a, b), controls (1)–(5) | `3_subspace/06_score.py` | `R3/steer_<M>_report.json` → `arms[...].delta.{lenient,unmarked}`, `contrasts` | exact |
| `fig:sweeps` (start block, rank, decodability) | `3_subspace/02_decodability.py`, `06_score.py` | `R3/steer_<M>_select.json` → `selection`; `R3/decodability_<M>.json` | exact |
| `tab:whisper-steer` | `3_subspace/12_whisper_steer_score.py` | `R3/whisper_steer_report_text.json` | exact (language-ID scores ≤ 2e-16) |
| `tab:whisper-wer` | `3_subspace/22_whisper_wer_score.py`, `24_whisper_wer_splice_score.py` | `R3/whisper_wer_{switchlingua,splice}.json` | exact |
| TTS block (c) | `tts/experiments/3_subspace/05_score.py` | `T3/steering_tts{,_excluded}.json` | exact |
| TTS erased to the global mean (`tab:steering-detail` (c); 66% of the steered drop) | same | `T3/steering_tts.json` → `arms.erase.delta.{lenient,shared}`; 66% = `arms.erase.delta.lenient.value / arms.toward_B.delta.lenient.value` | exact |

## 4. WLE

| paper | script | output → key | check |
|---|---|---|---|
| `tab:repair`, `tab:repair-detail` (recognizers) | `4_wle/04_score_switchlingua.py`, `05_score_spliced.py`, `06_tables.py` | `R4/tables.json` → `repair.<M>.<arm>` | exact |
| `tab:oracle` | same | `R4/tables.json` → `oracle` | exact |
| `tab:width` | same | `R4/tables.json` → `width` | exact |
| `tab:langset` | `4_wle/01_fit_subsets.py`, `06_tables.py` | `R4/tables.json` → `subsets`, `arms` | exact; subset bases bit-identical |
| WLE against the random subspace, paired per recording (0.16 to 0.28, every interval excludes zero) | same | recognizers: `R4/tables.json` → `contrasts.<set>.<M>.w2.random_minus_wle`; TTS: `T4/switchlingua_tts.json` → `contrasts.{wle_fixed-wle_fixed_random,wle_span-wle_span_random}` (sign reversed) | exact |
| `app:oracle`: the gap Δ_exact − shared Δ under no repair, WLE and the oracle | same | `R4/tables.json` → `specificity.<set>.<M>.<arm>` | exact |
| `tab:wle-examples` | `4_wle/07_examples.py` (reads the TTS's span transcripts too) | `$PI_DATA/work/wle/examples/examples_table.tex`, `R4/examples.json` | table byte-identical |
| TTS rows | `tts/experiments/4_wle/04_score_switchlingua.py` | `T4/switchlingua_tts.json` → `arms.<arm>`, `contrasts` | exact |

## Figures

| paper | script | inputs | check |
|---|---|---|---|
| `fig:bleed` | `figures/fig_bleed.py` | `R1`, `T1` | drawn numbers identical |
| `fig:probedelta`, `fig:steer` | `figures/fig_probe_steer.py` | `R2`, `R3`, `T2`, `T3` | drawn numbers identical |
| `fig:probe` | `figures/fig_probe_layers.py` | `R2/layers_*`, `T2/layers_cv3` | draws the refit curves (see Notes) |
| `fig:sweeps` | `figures/fig_sweeps.py` | `R3` | drawn numbers identical |
| `tab:unsharedfull` | `figures/fig_unshared.py` | `R1`, `metadata/` | byte-identical |
| `fig:examples` | `1_interference/10_example_transcripts.py`, `figures/fig_examples.py` | `R1/example_transcripts.json`, `metadata/` | cells, transcripts and colours identical |

## GPU stages, checked on subsets

| stage | subset | result |
|---|---|---|
| SwitchLingua decodes, 4 POWSM/PhoneticXeus readers | all 288 recordings | whole recordings identical (288/288; PhoneticXeus 285/286); spans 269–280/288 identical (see Notes) |
| Spliced FLEURS decodes, 4 readers | 16 clips × 3 cells | 80/80 identical per reader |
| WLE, window, random, oracle, widths, language subsets | 16 recordings + 16 clips per recognizer | identical |
| Probe activations and reads | 20 utterances, 8 recordings, 8 clips per model | POWSM identical; PhoneticXeus ≤ 0.031, Whisper ≤ 0.035 abs.; probe argmax agrees on ≥ 99.9% of frames |
| Steering decodes | 16 items × 27 arms per recognizer; Whisper 170 rows | POWSM 432/432, PhoneticXeus 430/432, Whisper 169/170 identical |
| Whisper WER decodes | 48 + 48 | 48/48; 47/48 (a comma) |
| TTS generation, activations, steering, WLE | 8–28 generations per experiment | speech tokens identical; activations identical |

## Notes

- **Fresh SwitchLingua audio.** Four French recordings on the hub now differ from the copies the
  stored decodes read, and 44 recordings differ by one quantization step in the decoded span cuts.
  Scored from fresh decodes, the SwitchLingua numbers move by at most 0.001 (e.g. PhoneticXeus
  Δ/r_SEP 0.786 → 0.787, shared Δ 0.167 → 0.168; POWSM Δ 0.448 → 0.447). The stored decodes
  reproduce them exactly.
- **Probe fits by layer.** The L-BFGS fits at the earliest layers of the main arm reach slightly
  different optima across runs and BLAS settings (at most 0.0018; TTS 0.004). No quoted recognizer
  number changes; the TTS block-6 score reads 0.695 against 0.694. `02_fit.py` uses 4 BLAS threads
  and 8 workers, the setting the released probes were fitted with; the released probes reproduce
  every readout exactly.
- **Same-phoneme γ.** The logistic fit moves by at most 1e-4 with the order of the design columns
  and the scipy version; no printed digit changes.
- **Numerics.** Pure-Python float sums use `phonint.stats.seqsum` (left to right), so results are
  identical across Python versions.
