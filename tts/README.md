# `tts/`: the IPA-conditioned CosyVoice3 model

An optional module, with its own environment. It runs the paper's TTS model
(Fun-CosyVoice3-0.5B-2512 with a LoRA adapter and a linear projection of PanPhon
features in place of the text input) and the TTS experiments. Inference only.
The core (`phonint/`) never imports this directory and never needs CosyVoice;
this directory imports `phonint` for data, scoring and the PhoneticXeus
transcription of generated speech.

The model receives IPA only, one input token per phoneme (its 24 PanPhon
features), and a fixed voice prompt: CosyVoice's own 3.5 s prompt clip. It
generates 25 speech tokens per second, which CosyVoice3's flow-matching module
and vocoder turn into 24 kHz audio. Sampling is CosyVoice3's (top-k 25), seeded
before each generation with `torch.manual_seed(seed);
torch.cuda.manual_seed_all(seed)`; every input is generated at seeds 0 to 3.

## Environment

Python 3.10 and a CUDA 12 GPU. From the repository root:

```bash
# CosyVoice is a git checkout, not a package; the code puts it on sys.path.
git clone https://github.com/FunAudioLLM/CosyVoice.git tts/third_party/CosyVoice
git -C tts/third_party/CosyVoice checkout 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
git -C tts/third_party/CosyVoice submodule update --init

uv venv --python 3.10 <env>
export VIRTUAL_ENV=<env>
uv pip install setuptools==79.0.1 wheel
uv pip install -r tts/requirements.txt --index-strategy unsafe-best-match \
    --no-build-isolation-package openai-whisper \
    --no-build-isolation-package pyworld
uv pip install --no-deps -e .

export PI_DATA=/path/to/data      # as in the main README
python scripts/fetch_release.py   # the TTS's language subspace and probe
```

`PI_COSYVOICE` points at another CosyVoice checkout. The versions in
`requirements.txt` are the ones the paper's generations were made with;
sampled tokens depend on them, so keep them.

Given the tokens, the vocoder's output depends on the number of CPU threads.
The stored SwitchLingua generations reproduce sample for sample at the default
thread count, and the Spliced FLEURS generations at 2 threads, which
`05_render_spliced.py` sets; the speech tokens do not depend on it.

## The model

```python
from phonint_tts import features, generate, model

tts = model.load()  # adapter from PI_TTS_ADAPTER or HF
phones, feats = features.ipa_to_features("bɔ̃ʒuʁ")
tokens = generate.generate(tts, feats, seed=0)
wav = generate.vocode(tts, tokens)  # float32 at tts.sample_rate
```

Run scripts with `tts/` and the repository root importable (each script does
this itself) and the GPU chosen with `CUDA_VISIBLE_DEVICES`.

- **Adapter.** `model.load(adapter)` takes a local directory holding
  `adapter.safetensors` and `adapter.json`, or a Hugging Face model id. Without
  an argument it reads `PI_TTS_ADAPTER`, else downloads `moranyanuka/cv3-panphon-lora`.
- **Base model.** Downloaded from `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` at a
  pinned revision into the Hugging Face cache; `PI_CV3_BASE` points at a local
  copy instead.
- **Input.** `features.ipa_to_features(ipa)` segments an IPA string without
  spaces with ipatok and returns one PanPhon row per phone.
  `language="german"` reads ʀ as ʁ, the symbol of every German training
  utterance. Inputs taken from the probe's IPAPack++ utterances (the probe fit
  and the steering experiment) pass their language, as in training; the
  code-switched sentences are read as written.
- **Length.** A generation emits at most 20 tokens per input phoneme.
  CosyVoice3's minimum length has no effect on this LM, and whole-input
  generation keeps that; chunked generation (`generate.generate_chunked`)
  enforces 2 tokens per phoneme from its second chunk on.
- **Edits.** `edit.DecodeEdit` acts on a block's output at the decode steps,
  the rows that emit speech tokens 1, 2, …: `("set", A, B, c)` moves the
  subspace coordinates of the row onto those of `c`, `("shift", v)` adds `v`.
  Blocks 0 to 22 can be edited; block 23's output is read before the final
  norm, so it is never edited.
- **Hidden states.** `hidden.forward(tts, feats, tokens)` runs one
  teacher-forced forward and returns every layer (-1 is the input embedding,
  23 the output of the final norm); token j is emitted by row n + 1 + j.

`tests/test_smoke.py` loads the adapter, generates and vocodes one IPA string
on the GPU and checks the shapes.

## Experiments

Intermediates go under `$PI_DATA/work/tts/<section>/`; each script is
re-runnable and skips what exists. Each section's `README.md` gives the
commands, and `results/` holds the tracked JSON the paper's tables and
figures read.

| section | what | paper |
|---|---|---|
| [`1_interference`](experiments/1_interference) | SEP and TOG generations of SwitchLingua and Spliced FLEURS, cut at the language boundary, transcribed by PhoneticXeus and scored: `results/switchlingua_tts.json`, `results/spliced_tts.json` | TTS rows of `fig:bleed` and `tab:bleeding-detail`; `tab:threecond` |
| [`2_probe`](experiments/2_probe) | the language probe on the LM's speech-token rows: per-layer fit (`results/layers_cv3.json`) and the SEP/TOG readout at block 7 with its join to the recall drop (`results/switchlingua_cv3.json`, `results/spliced_cv3.json`) | TTS panel of `fig:probe`; TTS rows of `fig:probedelta` |
| [`3_subspace`](experiments/3_subspace) | the TTS's whitened language subspace (blocks 0 to 22) and the steering edit on monolingual utterances: `results/steering_tts.json`, `results/steering_tts_excluded.json` | TTS row of `fig:steer`; `tab:steering-detail` (c); excluded targets in `app:subspace` |
| [`4_wle`](experiments/4_wle) | WLE with the fixed and the span window, its random-subspace and no-edit controls and the oracle: `results/switchlingua_tts.json` | TTS rows of `tab:repair` and `tab:repair-detail` |

Cutting a TOG generation needs a forced aligner, with its own environments
(`requirements-align.txt`).
