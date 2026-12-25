"""PhoneticXeus: the XEUS encoder with a CTC phone head, 20 ms frames.

It takes no language information. The model's code is loaded from its Hugging
Face snapshot at the pinned revision.
"""

import os

import numpy as np

from phonint import ctc

name = "xeus"
REPO_ID = "changelinglab/PhoneticXeus"
REVISION = "8d83dee94817a07dc150f87d08f7e0ee01bdb66d"
SR = 16000
FRAME_SEC = 0.02
BLANK_ID = 0
RECEPTIVE = 400


def load(device="cuda"):
    import huggingface_hub
    import transformers

    src = huggingface_hub.snapshot_download(REPO_ID, revision=REVISION)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    m = transformers.AutoModel.from_pretrained(src, trust_remote_code=True)
    return m.eval().to(device)


def inner(m):
    return getattr(m, "model", m)


def blocks(m):
    return inner(m).encoder.encoders


def n_blocks(m):
    return len(blocks(m))


def n_frames(n_samples):
    """Returns the encoder frames for ``n_samples`` of 16 kHz audio."""
    return max(1, int((n_samples - RECEPTIVE) // (FRAME_SEC * SR)) + 1)


def preprocess(wav, sr):
    """Returns a mono 16 kHz tensor, resampled with torchaudio."""
    import torch
    import torchaudio

    w = torch.as_tensor(np.asarray(wav, dtype=np.float32))
    if w.dim() == 2:
        w = w.mean(dim=0)
    return w if sr == SR else torchaudio.functional.resample(w, sr, SR)


def transcribe(m, wav, sr=SR):
    """Returns greedy CTC phones from the model's own ``transcribe``."""
    import torch

    with torch.no_grad():
        res = m.transcribe(preprocess(wav, sr), sampling_rate=SR)
    raw = (res[0].get("predicted_transcript") or "") if res else ""
    return [p for p in raw.split("/") if p]


def encode(m, wav, sr=SR, layers=None, want_ctc=True):
    """Encodes a clip; returns what `powsm.encode` returns."""
    from src.espnet_import import nets_utils  # from the model snapshot
    import torch

    net = inner(m)
    nb = len(net.encoder.encoders)
    layers = (
        list(range(-1, nb + 1)) if layers is None else [int(k) for k in layers]
    )
    dev = next(net.parameters()).device
    x = preprocess(wav, sr).to(dev, dtype=torch.float32).unsqueeze(0)
    slens = torch.tensor([x.shape[1]], dtype=torch.long, device=dev)
    grab = {}
    with torch.no_grad():
        feats, flens = net._apply_preprocessing(x, slens)
        h = net.encoder.embed.register_forward_hook(
            lambda _m, _i, o: grab.update(x=o[0] if isinstance(o, tuple) else o)
        )
        try:
            enc, olens, _ = net.encoder(
                feats,
                flens,
                masks=nets_utils.make_pad_mask(flens).to(dev),
                return_all_hs=True,
            )
        finally:
            h.remove()
        final, inters = enc if isinstance(enc, tuple) else (enc, [])
        t = int(olens[0].item())
        bank = {-1: grab["x"], nb: final}
        for i, hs in enumerate(inters):
            bank[i] = hs[0] if isinstance(hs, tuple) else hs
        hid = torch.stack([bank[k][0, :t, :] for k in layers], dim=0)
        logp = None
        if want_ctc:
            logp = net.ctc.log_softmax(final)[0, :t, :].float().cpu().numpy()
    return {
        "H": hid.float().cpu().numpy(),
        "layers": layers,
        "n_frames": t,
        "ctc": logp,
    }


class CTC:
    """Token ids to phones."""

    def __init__(self, m):
        self.tok = list(inner(m).token_list)
        self.blank = BLANK_ID

    def from_logp(self, logp):
        return self.from_ids(ctc.greedy_ids(logp, self.blank))

    def from_ids(self, ids):
        return [
            p
            for p in (self.tok[i] for i in ids)
            if not (p.startswith("<") and p.endswith(">"))
        ]
