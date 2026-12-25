"""Builds CosyVoice3 with the IPA adapter: a PanPhon projection and LM LoRA.

The base model is ``Fun-CosyVoice3-0.5B-2512``, unchanged. The adapter replaces
the text input: the LM input is ``[sos] + proj(features) + [task]``. The voice
is CosyVoice's own 3.5 s prompt clip, the same for every generation.

Locations, each overridable:
  * the CosyVoice checkout: ``$PI_COSYVOICE``, else
    ``tts/third_party/CosyVoice``;
  * the base model: ``$PI_CV3_BASE`` (a local directory), else downloaded from
    Hugging Face at the pinned revision;
  * the adapter: the ``adapter`` argument or ``$PI_TTS_ADAPTER`` (a local
    directory or a Hugging Face repo id), else
    ``moranyanuka/cv3-panphon-lora``.
"""

import json
import os
import pathlib
import sys

TTS_DIR = pathlib.Path(__file__).resolve().parents[1]
BASE_REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
BASE_REVISION = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"
ADAPTER_NAME = "cv3-panphon-lora"
ADAPTER_FILE = "adapter.safetensors"
ADAPTER_CONFIG = "adapter.json"
PROMPT_TEXT = (
    "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"
)
D = 896
N_BLOCKS = 24
TOK_HZ = 25


def cosyvoice_root():
    """Returns the CosyVoice checkout and makes it importable."""
    root = pathlib.Path(
        os.environ.get("PI_COSYVOICE", TTS_DIR / "third_party" / "CosyVoice")
    )
    if not (root / "cosyvoice").is_dir():
        raise SystemExit(
            f"No CosyVoice checkout at {root}; see tts/README.md "
            "or set PI_COSYVOICE."
        )
    for p in (root / "third_party" / "Matcha-TTS", root):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return root


def base_dir():
    """Returns the local directory of the base model."""
    local = os.environ.get("PI_CV3_BASE")
    if local:
        return pathlib.Path(local)
    import huggingface_hub

    return pathlib.Path(
        huggingface_hub.snapshot_download(BASE_REPO, revision=BASE_REVISION)
    )


def adapter_dir(adapter=None):
    """Returns the local directory holding the adapter files."""
    spec = adapter or os.environ.get("PI_TTS_ADAPTER")
    if spec is None:
        ns = os.environ.get("PI_HF_NAMESPACE", "moranyanuka")
        spec = f"{ns}/{ADAPTER_NAME}"
    if pathlib.Path(spec).is_dir():
        return pathlib.Path(spec)
    import huggingface_hub

    return pathlib.Path(huggingface_hub.snapshot_download(spec))


class TTS:
    """CosyVoice3 with the adapter loaded.

    Attributes:
      lm: CosyVoice3's LM wrapper (``inference_wrapper``, ``speech_embedding``).
      hf: The LoRA-injected Qwen2 model inside it (``layers``, ``norm``).
      proj: The PanPhon projection, 24 to 896.
      sos, task: The (1, 1, 896) start and task embeddings.
      prompt: The frontend's features of the voice prompt.
      sample_rate: Output rate of the vocoder (24 kHz).
    """

    def __init__(self, adapter=None):
        import peft
        import safetensors.torch
        import torch

        root = cosyvoice_root()
        from cosyvoice.cli import cosyvoice

        ad = adapter_dir(adapter)
        cfg = json.loads((ad / ADAPTER_CONFIG).read_text(encoding="utf-8"))
        self.m = cosyvoice.CosyVoice3(
            str(base_dir()), load_trt=False, load_vllm=False, fp16=False
        )
        self.lm = self.m.model.llm
        self.dev = self.m.model.device
        for p in self.lm.parameters():
            p.requires_grad_(False)
        peft.inject_adapter_in_model(
            peft.LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=0.0,
                target_modules=cfg["lora_targets"],
            ),
            self.lm.llm.model,
        )
        self.proj = torch.nn.Linear(cfg["num_feats"], D).to(self.dev)
        self.proj.eval()
        w = safetensors.torch.load_file(
            str(ad / ADAPTER_FILE), device=str(self.dev)
        )
        self.proj.load_state_dict(
            {"weight": w["proj.weight"], "bias": w["proj.bias"]}
        )
        named = dict(self.lm.named_parameters())
        lora = {k[5:]: v for k, v in w.items() if k.startswith("lora.")}
        if not lora or set(lora) - set(named):
            raise SystemExit(f"{ad / ADAPTER_FILE} does not match the model")
        with torch.no_grad():
            for n, p in lora.items():
                named[n].copy_(p)
        self.hf = self.lm.llm.model
        self.sos = self.lm.speech_embedding.weight[self.lm.sos].view(1, 1, -1)
        self.task = self.lm.speech_embedding.weight[self.lm.task_id].view(
            1, 1, -1
        )
        self.prompt = self.m.frontend.frontend_zero_shot(
            "Please say something.",
            PROMPT_TEXT,
            str(root / "asset" / "zero_shot_prompt.wav"),
            self.m.sample_rate,
            "",
        )
        self.sample_rate = self.m.sample_rate

    def blocks(self):
        """The 24 decoder blocks; a forward hook on block b sees its output."""
        return self.hf.model.layers


def load(adapter=None):
    """Returns a `TTS` on the visible GPU (set ``CUDA_VISIBLE_DEVICES``)."""
    return TTS(adapter)
