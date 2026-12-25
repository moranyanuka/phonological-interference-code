# 4. Windowed language estimation (WLE)

WLE replaces each frame's coordinates in the language subspace with those of a
short window around it (`phonint/wle.py`). The recording is encoded in windows
of 2 s at 1 s hops, each frame taking its coordinates from the window in which
it lies farthest from a cut edge (a recording no longer than one window is one
window). The whole recording is then encoded with, at every edited block,
`h <- h − A(Bᵀh − Bᵀh_window)`: POWSM blocks 6 to 8, PhoneticXeus blocks 14 to
18, the whitened basis of `experiments/3_subspace` at rank 15. POWSM is read
through its CTC head.

WLE works for the languages its basis was fitted on: with neither of a recording's languages in the
basis it removes little or no interference (`tab:langset`). The released bases cover 16 languages;
the main README shows how to fit one for others.

Conditions (`--arm`):

- `wle`: WLE as above.
- `window`: the sliding window. Every frame is decoded from its window, with
  no full pass.
- `random`: WLE through a random orthonormal basis of the same rank
  (`subspace.random_blocks`, seed 1).
- `oracle`: each frame's coordinates set to the mean of the language it
  belongs to, from the known boundary (the class means stored with the basis).
  No window is computed.
- `oracle_random`: the oracle's targets through the random basis.

`--width` sets the window (1 to 4 s, hop half the width). `--languages` uses a
basis fitted on a subset of the 16 languages at its full rank, one less than
its number of languages (`wle.SUBSETS`): `cs7` (the seven languages of the
code-switched pairs), `ie8` (the eight Indo-European), `nonie8` (the other
eight), `other9` (the nine in no pair), `minus_<c>` (the 16 without partner
`c`) and `minus_en_<c>` (the 16 without `c` and English). `--rank` sets the
random control's rank.

Each condition is named by its label, e.g. `wle_w2`, `window_w1`,
`random-r6_w2`, `wle-cs7_w2`, `oracle`.

## Metrics

Interference Δ is that of `experiments/1_interference` (lower is better), with
the whole input decoded under the condition:

- SwitchLingua: `Δ = r_min(SEP) − r_min(arm)` over the recordings with a SEP
  and a non-empty unedited whole decode (265 for PhoneticXeus, 266 for POWSM).
- Spliced FLEURS: `Δ = r_min(SAME) − r_min(TOG under the arm)`, SEP and SAME
  unedited, over the clips with r_min in all three cells (282).

95% bootstrap intervals over recordings or clips. `none` is the unedited
decode. Two derived shares: the share of Δ removed, `(Δ_none − Δ_arm) /
Δ_none`, and the share of the window's reduction, `(Δ_none − Δ_arm) / (Δ_none
− Δ_window)` with the window at the same width (1 = as much as the window, 0 =
none).

## Running

Needs the unedited decodes of `experiments/1_interference` (both sets, both
models) and the released bases under `$PI_DATA/release/bases`.

    # bases on language subsets, from the probe's activations (experiments/2_probe/01_acts.py)
    python experiments/4_wle/01_fit_subsets.py --model M

    # decodes (GPU); one call per condition
    python experiments/4_wle/02_decode_switchlingua.py --model M --arm wle
    python experiments/4_wle/03_decode_spliced.py --model M --arm wle
    #   the paper's conditions, on both sets:
    #   --arm {wle,window,random} --width {1,2,3,4}
    #   --arm {oracle,oracle_random}
    #   --arm wle --languages {cs7,ie8,nonie8,other9,minus_<c>,minus_en_<c>}, c in de es fr hi it ko
    #   --arm random --rank {6,7,8,12,13,14}

    python experiments/4_wle/04_score_switchlingua.py --model M
    python experiments/4_wle/05_score_spliced.py --model M
    python experiments/4_wle/06_tables.py
    python experiments/4_wle/07_examples.py

`02` and `03` take `--subset N` / `--limit N` for a quick run on N inputs.
`07_examples.py` also reads the TTS's span transcripts
(`work/tts/switchlingua/{lmspan,base,wle_span}/spans.jsonl`, written by `tts/`).

## Outputs

- `results/switchlingua_<M>.json`: `none` and `arms.<label>`, each with
  `levels` (mean r_min with the whole decode under the condition: `lenient`,
  `strict`, `shared`) and `compare` (Δ `lenient`, `lenient_rel`, Δ_exact
  `strict`, shared-tier Δ `shared`, `shared_rel`, and `specificity`, the
  per-recording Δ_exact − shared Δ, which is 0 when unshared and shared
  phonemes fall alike; value, interval, n). `contrasts.w<W>` pairs WLE per
  recording with each other condition at width W: `<other>_minus_wle` =
  Δ(other) − Δ(wle), positive when WLE leaves less interference (`none`,
  `random`, `window`).
  `one_window` lists the recordings no longer than one window.
- `results/spliced_<M>.json`: the same per condition, with `n_scored`; the
  contrasts pair TOG per clip over the clips with r_min under SAME and both
  TOGs.
- `results/tables.json`: per set, model and label `delta`, `ci`, `n`,
  `r_min`, `rel`, `removed`, `share`; the paper tables drawn from them;
  `contrasts` and `specificity` copied from the two score files.
- `results/subset_bases_<M>.json`: frames per language for each subset basis.
- `results/examples.json`: r_min under SEP, TOG and WLE per recording and
  model (the TTS averaged over its four seeds), the recordings that qualify
  (r_min drops by at least 0.5 from SEP to TOG and WLE brings it back to within
  0.1 of SEP), the candidates (qualifying in all three models) and `typical`
  (of the recordings with any drop, those in which WLE recovers at least half
  of it). The table itself, which quotes the sentences, goes to
  `$PI_DATA/work/wle/examples/examples_table.tex`.

## Paper map

| paper | file | keys |
|---|---|---|
| Table `tab:repair`, recognizer rows | `tables.json` | `repair.<M>.{none,wle_w2,oracle}.{r_min,delta,removed}` |
| Table `tab:repair-detail`, recognizer rows | `tables.json` | `repair.<M>.{none,window_w2,wle_w2,random_w2}.{r_min,delta,ci}` |
| Table `tab:oracle` | `tables.json` | `oracle.<set>.<M>.{none,window_w2,wle_w2,random_w2,oracle,oracle_random}.{delta,ci}` |
| Table `tab:width` | `tables.json` | `width.<set>.<M>.{none,window_w<w>,wle_w<w>,random_w<w>}.{delta,ci}` |
| Table `tab:langset` | `tables.json` | `subsets.<set>.<M>.<group>` (share range), `arms.<set>.<M>.{none,window_w2}.delta` |
| Table `tab:wle-examples` | `work/wle/examples/examples_table.tex` | text: `results/examples.json` `candidates`, `typical` |
| `app:repair`: WLE leaves less interference than the random subspace, paired per recording (recognizer rows) | `tables.json` | `contrasts.switchlingua.<M>.w2.random_minus_wle` |
| WLE against no intervention and the sliding window, paired, per set and width | `tables.json` | `contrasts.<set>.<M>.w<W>.{none,window}_minus_wle` |
| `app:oracle` Results: shared/unshared gap (Δ_exact − shared Δ) under no intervention, WLE and the oracle | `tables.json` | `specificity.<set>.<M>.{none,wle_w2,oracle}` |
