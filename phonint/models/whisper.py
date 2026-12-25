"""Whisper large-v3: the encoder is probed and edited; the decoder writes text.

The encoder sees one 30 s window; frames are 20 ms and only the
``n_samples // 320`` frames covering the clip are read.
"""

import numpy as np

from phonint import paths

name = "whisper"
SR = 16000
FRAME_SEC = 0.02
HOP = 320
MODEL = "large-v3"


def load(device="cuda", model=MODEL, encoder_only=False, download_root=None):
    import torch
    import whisper

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    root = download_root or paths.data("models", "whisper", make=True)
    m = whisper.load_model(model, device="cpu", download_root=str(root))
    if encoder_only:
        del m.decoder
    return m.to(device).eval()


def blocks(m):
    return m.encoder.blocks


def n_blocks(m):
    return len(m.encoder.blocks)


def n_frames(n_samples):
    return max(1, int(n_samples) // HOP)


def window_mel(m, wav, window="decision"):
    """Log-mel of one 30 s window.

    ``decision`` pads with 30 s of zeros before trimming, as language detection
    does; ``decode`` trims the padding first, as ``whisper.decode`` does.
    """
    import torch
    import whisper

    a = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    mel = whisper.log_mel_spectrogram(
        a, m.dims.n_mels, padding=whisper.audio.N_SAMPLES
    )
    if window == "decode":
        mel = mel[:, : mel.shape[-1] - whisper.audio.N_FRAMES]
    mel = whisper.pad_or_trim(mel, whisper.audio.N_FRAMES)
    return mel.to(next(m.encoder.parameters()).device).half().unsqueeze(0)


def encode(m, wav, sr=SR, layers=None, want_ctc=False, window="decision"):
    """Encodes a clip of at most 30 s at 16 kHz, like `powsm.encode`."""
    import torch

    del want_ctc
    if sr != SR:
        raise ValueError(f"Resample to {SR} Hz first.")
    enc = m.encoder
    nb = len(enc.blocks)
    layers = (
        list(range(-1, nb + 1)) if layers is None else [int(k) for k in layers]
    )
    t = n_frames(len(wav))
    bank, want = {}, set(layers)

    def keep(k):
        def hook(_mod, _inp, out):
            if k in want:
                x = out
                if k == -1:
                    x = torch.nn.functional.gelu(out).permute(0, 2, 1)
                bank[k] = x[0, :t].float()

        return hook

    hs = [enc.conv2.register_forward_hook(keep(-1))]
    hs += [b.register_forward_hook(keep(i)) for i, b in enumerate(enc.blocks)]
    try:
        with torch.no_grad():
            final = enc(window_mel(m, wav, window))
    finally:
        for h in hs:
            h.remove()
    if nb in want:
        bank[nb] = final[0, :t].float()
    hid = torch.stack([bank[k] for k in layers], dim=0)
    return {
        "H": hid.cpu().numpy(),
        "layers": layers,
        "n_frames": t,
        "ctc": None,
    }
