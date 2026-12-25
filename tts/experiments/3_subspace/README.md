# Steering the TTS's language subspace

Monolingual held-out utterances are generated from their IPA while the
language subspace of the LM is edited at every decode step, and the generated
speech is transcribed by PhoneticXeus. The question is whether pointing the
subspace at another language B removes the phonemes of the utterance's own
language A that B lacks (unshared phonemes) more than the rest (shared
phonemes). Feeds the TTS row of `fig:steer`, part (c) of
`tab:steering-detail`, and the paragraph on excluded target languages in
`app:subspace`.

## Design

* Subspace: the whitened rank-15 basis of each block from 14 to 22, fitted on
  the speech-token rows of the probe's 16,000 training utterances (block 23's
  output is taken before the final norm and is not edited). Block 14 is the
  start the selection rule picked on the development speakers; it is fixed
  here.
* Items: `targets.jsonl`, the test-speaker utterances with a target language
  B and a control language C, reduced by `02_items.py` (utterances the TTS was
  trained on, and those with no position unshared against B, are dropped).
  The reference is the IPA the model is given, read through
  `features.ipa_to_features(text, language=<lang>)`; unshared sets come from
  the training utterances' references by the rule in `phonint_tts.steering`
  (at least 3 occurrences in A, none in B).
* Arms (`phonint_tts.steering.ARMS`), each paired with `base` at the same
  sampler seed:

  | arm | edit at each decode step of blocks 14..22 | seeds |
  |---|---|---|
  | `base` | none | 0-3 |
  | `toward_B` | rank-15 coordinates set to B's centroid | 0-3 |
  | `pair_B` | rank 1, along A's centroid to B's | 0-3 |
  | `erase` | rank-15 coordinates set to the mean of the 16 centroids (no target) | 0-3 |
  | `rand1` | shift of `toward_B`'s mean size per block, along `c_B - c_A` projected on a random rank-15 subspace (seed 1) | 0-3 |
  | `toward_C` | rank 15 set to the control language C's centroid | 0 |
  | `rand2` | as `rand1`, random subspace seed 2 | 0 |

* Scopes: `headline` (2,071 utterances; every target but Korean, Zulu,
  Kinyarwanda and Vietnamese, whose generations run long) and `excluded`
  (707 utterances with one of those four as B; `base` and `toward_B` only).

## Metrics

All recalls are over the unit (one generation: utterance and seed), averaged
within each source language, then over languages. Intervals: 95% percentile
bootstrap, 2,000 draws, utterances resampled within language.

* `levels.recall_lenient`: share of the reference's positions unshared
  against B whose aligned token is the phoneme itself or a phoneme outside B's
  inventory; `recall_strict` counts only the phoneme itself. Higher keeps more
  of A.
* `levels.recall_shared`: exact-match share of every other position.
* `delta.lenient` / `delta.shared`: recall under `base` minus under the arm,
  paired by unit; `rel` is the drop over `base`'s level (ratio of means). The
  baseline is `base`; the null is `rand1`/`rand2`.
* `profile.strict.value`: relative shared drop over relative unshared drop
  (0: the rest untouched, 1: it falls as far).
* `d_outcome.<o>`: change in the share of unshared positions realized as an
  exact match, a phoneme of B (`partner_sub`), another phoneme, or a deletion.
* `levels.intr_B`, `d_intr_B`: transcript tokens unshared for B against A per
  100 tokens; `d_intr_B_notC` the same over B's phonemes that C also lacks.
* `gate`: median PER of the arm's transcript against `base`'s
  (`median_self_per`, at most 0.5 to pass) and median token-count ratio
  (`median_len_ratio`, within 0.5-1.5). `levels.per_ref` / `fer_ref`: PER and
  PanPhon feature edit distance against the reference, per reference phoneme.
* `contrasts.pair_B`: `pair_B`'s drop over `toward_B`'s (`ratio`).
  `contrasts.rand1`/`rand2`: recall under the random shift minus under
  `toward_B` (unshared, lenient); `*_shared` on shared positions; >0 means the
  language edit removes more than a shift of the same size. `contrasts.toward_C`:
  B-only phonemes per 100 tokens under `toward_B` minus under `toward_C`
  (`delta_C` on the `toward_C` arm is the drop of A's phonemes unshared
  against C).

## Running

Environment: the TTS environment (see `tts/README.md`); the scorer also runs
in the core environment and gives the same file. Needs from
`tts/experiments/2_probe`: `work/tts/2_probe/acts_cv3.pt` (speech-token rows
by block, from its `02_acts.py`) and `metadata/probe_text.jsonl.gz` (the IPA
the TTS is given for each probe utterance).

```sh
python tts/experiments/3_subspace/01_fit_bases.py
python tts/experiments/3_subspace/02_items.py
for s in headline excluded; do
  CUDA_VISIBLE_DEVICES=0 python tts/experiments/3_subspace/03_generate.py --scope $s
done
CUDA_VISIBLE_DEVICES=0 python tts/experiments/3_subspace/04_transcribe.py
python tts/experiments/3_subspace/05_score.py
python tts/experiments/3_subspace/05_score.py --scope excluded
```

`03_generate.py` and `04_transcribe.py` are resumable and take
`--shard i --n-shards n` (several processes fit on one GPU); a `rand` arm
reads `toward_B`'s edit sizes from rows already written, so `toward_B` must be
generated first for the same utterances. The full run is 50,662 generations.

## Results

| file | paper |
|---|---|
| `results/steering_tts.json` | `fig:steer` TTS row (`arms.<arm>.delta.lenient`, `delta.shared`, `profile.strict`, `levels.recall_lenient` / `recall_shared` of `base`); `tab:steering-detail` (c) (the same plus `contrasts`, `delta_C`, `d_intr_B_notC`, `gate`; its row "Erased to global mean" is `arms.erase.delta.lenient`, `arms.erase.delta.shared` and their ratio). The main text's share of the targeted edit's loss that erasing produces in the TTS is `arms.erase.delta.lenient.value / arms.toward_B.delta.lenient.value` |
| `results/steering_tts_excluded.json` | `app:subspace`, excluded targets (`delta.*.rel`, `levels.per_ref` / `fer_ref`, `gate`) |
