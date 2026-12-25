# Third-party models, data and code

The code in this repository is released under Apache-2.0 (`LICENSE`). It downloads, but does not
contain, the models and data below. Each keeps its own licence.

## Models

| model | source (pinned revision) | licence |
|---|---|---|
| POWSM | `espnet/powsm` @ `21ffa41` | CC-BY-4.0 |
| PhoneticXeus | `changelinglab/PhoneticXeus` @ `8d83dee` | Apache-2.0 at this revision (later revisions are CC-BY-NC-SA-4.0) |
| Whisper large-v3 | `openai/whisper` @ `8609812` | MIT |
| Fun-CosyVoice3-0.5B-2512 (`tts/` only) | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | Apache-2.0 |
| CosyVoice code (`tts/` only) | `FunAudioLLM/CosyVoice` @ `074ca6d` | Apache-2.0 |
| Qwen3-ForcedAligner-0.6B (`tts/` alignment only) | `Qwen/Qwen3-ForcedAligner-0.6B` | Apache-2.0 |
| MMS forced aligner (`tts/` alignment of the spliced renders only) | `MahmoudAshraf/mms-300m-1130-forced-aligner` | CC-BY-NC-4.0 |

## Data

| data | source | licence |
|---|---|---|
| SwitchLingua (audio) | `Shelton1013/SwitchLingua_audio`, gated | CC-BY-NC-4.0; fetched by the user, never redistributed |
| FLEURS | `google/fleurs` | CC-BY-4.0 |
| FLEURS-IPA | `anyspeech/fleurs_ipa` | no licence stated on the card; derived from FLEURS (CC-BY-4.0) |
| IPAPack++ | `anyspeech/ipapack_plus_train_*` | CC-BY-4.0 |

`metadata/` ships text derived from these sources: SwitchLingua item ids, word language tags, IPA
references and boundary times (CC-BY-NC-4.0, as the source); FLEURS and IPAPack++ transcriptions
for the Whisper steering items and the probe manifest (CC-BY-4.0, with attribution).

## Libraries

| library | licence |
|---|---|
| ESPnet (`espnet/espnet` @ `c55c74d`) | Apache-2.0 |
| PyTorch, torchaudio | BSD-3-Clause |
| transformers, huggingface_hub, safetensors | Apache-2.0 |
| PanPhon | MIT |
| NumPy, SciPy, scikit-learn | BSD-3-Clause |
| librosa | ISC |
| soundfile | BSD-3-Clause |
| matplotlib | PSF-based (matplotlib licence) |
| jiwer | Apache-2.0 |
| lingua-language-detector | Apache-2.0 |
| peft (`tts/` only) | Apache-2.0 |
| qwen-asr (`tts/` alignment only) | Apache-2.0 |
| ffmpeg (system binary, audio decoding) | LGPL-2.1+ / GPL depending on build |
