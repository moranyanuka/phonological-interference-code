# 3. The language subspace: bases, steering, Whisper

At every encoder block, the 16 language centroids of the probe's training
frames (16,000 IPAPack++ utterances) span 15 directions. The whitened
construction takes the singular directions `V` of the centred centroids after
whitening by the mean within-language covariance `Sigma_w` (ridge
`1e-3 · tr(Sigma_w) / D`), with `A = Sigma_w^½ V` and `B = Sigma_w^-½ V`, so
`B_kᵀ A_k = I`. The raw construction uses the orthonormal directions of the
centred centroids (`A = B = V`). An edit at rank `k` replaces the subspace
coordinates of every frame, `h ← h − A_k B_kᵀ (h − c)`, at every block from a
start block to the last (`phonint/steer.py`, `phonint/edit.py`). The paper's
edit is whitened, rank 15, from block 6 of POWSM's 9 blocks, 14 of
PhoneticXeus's 19 and 21 of Whisper large-v3's 32.

## Bases

    python experiments/3_subspace/01_fit_bases.py --model M      # M = powsm, xeus, whisper
    python experiments/3_subspace/02_decodability.py --model M   # M = powsm, xeus

`01` reads `work/2_probe/acts_<M>.pt` (`experiments/2_probe/01_acts.py`) and
writes `release/bases/<M>/{whitened,raw}_L<b>` with `A`, `B`, `C`, `m`, `S`,
`V` and, whitened, `Sigma_w`. `02` refits the probe inside the rank-k
coordinates `B_kᵀ h` at every block and reads it on the held-out frames:
`results/decodability_<M>.json`, `per_block[i].decode.<raw|whitened|random>
.<k>.prob` (balanced mean probability of the true language, chance 1/16) and
`acc`.

## Steering the recognizers

    python experiments/3_subspace/03_marked_sets.py
    python experiments/3_subspace/04_items.py
    python experiments/3_subspace/05_decode.py --model powsm --tier select --arms @layers
    python experiments/3_subspace/05_decode.py --model powsm --tier select --arms @ranks:whitened:6
    python experiments/3_subspace/05_decode.py --model powsm --tier report --arms @report:6:12:13
    python experiments/3_subspace/06_score.py --model powsm --tier select
    python experiments/3_subspace/06_score.py --model powsm --tier report

(PhoneticXeus: start 14.) A phoneme of A is unshared with B when A's training
references use it at least three times and B's never. Each of the 5,800
held-out test utterances gets a target B and a third language C; its speaker
groups go to the development tier (`select`, 2,906 targeted utterances), on
which the start block was chosen, or the test tier (`report`, 2,890), on which
every number is read. `05` decodes with greedy CTC (GPU; `--shard`/`--n-shards`
split the items). Arm tags are `set:<cons>:L<start>:k<k>:<cum|one>:<B|C>`
(`cum`: every block from the start; `one`: the start block alone), `erase`
(every frame to the mean of the 16 centroids), `rand` (a random subspace of
the same rank, shifted by the same length per block), `pair` (one direction,
from A's centroid to the target's) and `pairrand`.

`06` writes `results/steer_<M>_<tier>.json`; its docstring defines every key.
Recall is balanced (mean within language, then over the 16 languages), with a
95% bootstrap interval over speaker groups within language (2,000 draws).

The start block (`selection.<cons>.start_star` in `06_score.py`) is the latest
start whose cumulative rank-15 drop reaches 0.9 of the largest over all starts:
block 6 on POWSM, 14 on PhoneticXeus.

## Steering Whisper large-v3

    python experiments/3_subspace/10_whisper_steer_items.py
    python experiments/3_subspace/11_whisper_steer_decode.py --tier select --readout token \
        --n-per-lang 16 --arms @wlayers,@ranks:raw:21,@ranks:whitened:21
    python experiments/3_subspace/11_whisper_steer_decode.py --tier report --readout text \
        --arms @wreport:21:13 --batch-utts 2
    python experiments/3_subspace/12_whisper_steer_score.py --tier select --readout token --n-per-lang 16
    python experiments/3_subspace/12_whisper_steer_score.py --tier report --readout text

The items whose language and target have a Whisper language token (14
languages; 2,345 test utterances, 2,027 with a C). The edit acts on the
clip's own frames of the 30 s window. `11` reads the language-token
probabilities and, with `--readout text`, decodes greedily twice: free
(Whisper picks the language) and forced (A's token given). The transcript's
language is read by `lingua` (`LB`, `LA`). The reference spellings ship in
`metadata/whisper_steer_text.json`. `12` writes
`results/whisper_steer_<tier>_<readout>.json` (keys in its docstring). On the
development tier the start block is 21 for both constructions.

## Whisper word error rate

    python experiments/3_subspace/20_whisper_wer_items.py
    python experiments/3_subspace/21_whisper_wer_decode.py --set switchlingua
    python experiments/3_subspace/22_whisper_wer_score.py
    python experiments/3_subspace/23_whisper_wer_splice_items.py
    python experiments/3_subspace/21_whisper_wer_decode.py --set splice
    python experiments/3_subspace/24_whisper_wer_splice_score.py

Whisper picks the language itself (temperature 0, beam 5). WER is the sum of
word errors over the sum of reference words after removing case and
punctuation (lower is better). On SwitchLingua, SEP is each span alone and TOG
the whole recording, aligned to the whole reference with each error charged to
its span. On Spliced FLEURS, SEP is a half beside another speaker of its own
language (`same`) and TOG beside the other language. Δ is TOG minus SEP,
paired, with 95% bootstrap intervals over recordings or clips.
`picked_language` splits the recordings by the language Whisper picks for the
whole input. `picked_span` is the span in that language and `other_span` the
other; recordings where it picks a third language are counted
(`n_third_language`, `third_language`) and left out. `other_span_empty`
counts the other spans with no words in the transcript.

## Paper map

| paper | file | keys |
|---|---|---|
| `fig:steer`, Table `tab:steering-detail` (a, b): toward B | `steer_<M>_report.json` | `arms["set:whitened:L<s>:k15:cum:B"].delta.lenient` (Δ unshared), `.delta.unmarked` (Δ shared), `arms.base.levels.{recall_lenient,recall_unmarked}` (unedited) |
| same: toward C (against C) | same | `arms["set:whitened:L<s>:k15:cum:C"].delta_C` |
| same: one direction, erased, random shifts | same | `arms["pair:whitened:L<s>:cum:B"]`, `arms["erase:whitened:L<s>:k15:cum"]`, `arms["rand:whitened:L<s>:k15:cum:s<1|2>"]`, `.delta.{lenient,unmarked}` |
| same: Δ_sh / Δ_unsh column | same | `.delta.unmarked.value / .delta.lenient.value` |
| `app:subspace` controls (3): B-only phonemes per 100 | same | `arms["set:…:B"].d_intr_B_notC` (7.3, 4.6), `arms.base.levels.intr_B_notC` (0.02, 0.04), `arms["set:…:C"].d_intr_B_notC` |
| controls (4): one direction 97% | same | `contrasts["PAIR:pair:whitened:L<s>:cum:B"].ratio` |
| controls (5): shared/unshared ratio 0.29, 0.23 vs 0.37, 0.29 | same | `arms["set:<whitened|raw>:L<s>:k15:cum:B"].profile.strict` |
| rank 8 reaches 72% | same | `delta.lenient` of `k8` over `k15` |
| notation reading, at most 0.02 | same | `.delta.notation_lenient` against `.delta.lenient` |
| 22 shared edits within 0.022 | `steer_<M>_{select,report}.json` | `arms.*.delta.lenient` of the arms in both files |
| `fig:sweeps` left (start block, dev) | `steer_<M>_select.json` | `arms["set:<cons>:L<b>:k15:<cum|one>:B"].delta.{lenient,unmarked}`, `selection` |
| `fig:sweeps` middle (rank, test) | `steer_<M>_report.json` | `arms["set:<cons>:L<s>:k<k>:cum:B"].delta.lenient` |
| `fig:sweeps` right, "k = 7 reads ≥ 0.94" | `decodability_<M>.json` | `per_block[s].decode.<cons>.<k>.prob` |
| Table `tab:whisper-steer`, "28%", "+0.19", "0.02" | `whisper_steer_report_text.json` | `arms["set:whitened:L21:k15:cum:<B|C>"]`, `erase:…`, `rand:…:s1`, `.delta.{pB,LB,pA}`; `.levels.topB.arm` (28%), `.levels.pA.base` (0.963); toward C `.delta.pT`; `.delta.cer_forced` |
| Whisper start block 21 | `whisper_steer_select_token.json` | `selection.<cons>.start_star` |
| Table `tab:whisper-wer` | `whisper_wer_switchlingua.json`, `whisper_wer_splice.json` | `wer.whole.{sep,tog,delta}` / `wer.{same,tog,delta}`; `picked_language.{picked_span,other_span,n,n_third_language,third_language,other_span_empty}`; Spliced FLEURS text: `by_position`, `without_english`, `per_pair` |
