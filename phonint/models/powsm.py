"""POWSM: an E-Branchformer encoder with a CTC head and an attention decoder.

Transcripts: greedy CTC off the encoder (``ctc``), the attention decoder's
beam-5 output under ``<unk>`` (``att``) or under a given language tag
(``att_tag``). Encoder frames are 40 ms; inputs under 1 s are zero-padded.
"""

import pathlib
import tempfile

import numpy as np

from phonint import audio
from phonint import ctc

name = "powsm"
REPO_ID = "espnet/powsm"
REVISION = "21ffa410432ace159f3c1fdeed304c70eddf7d34"
SR = 16000
FRAME_SEC = 0.04
TAGS = {
    "en": "<eng>",
    "de": "<deu>",
    "es": "<spa>",
    "fr": "<fra>",
    "hi": "<hin>",
    "it": "<ita>",
    "ko": "<kor>",
}


def _config(snap, rel):
    import yaml

    y = yaml.safe_load(open(snap / rel, encoding="utf-8"))
    if y.get("bpemodel"):
        y["bpemodel"] = str(snap / y["bpemodel"])
    nc = y.get("normalize_conf") or {}
    if nc.get("stats_file"):
        nc["stats_file"] = str(snap / nc["stats_file"])
    out = pathlib.Path(tempfile.mkdtemp(prefix="powsm_")) / "config.yaml"
    yaml.safe_dump(y, open(out, "w", encoding="utf-8"))
    return str(out)


def load(device="cuda", tag="<unk>", beam_size=5, nbest=1):
    """Loads espnet's ``Speech2Text`` (CTC weight 0) at the pinned revision."""
    from espnet2.bin import s2t_inference
    import huggingface_hub
    import yaml

    snap = pathlib.Path(
        huggingface_hub.snapshot_download(REPO_ID, revision=REVISION)
    )
    meta = yaml.safe_load(open(snap / "meta.yaml", encoding="utf-8"))
    m = s2t_inference.Speech2Text(
        s2t_train_config=_config(snap, meta["yaml_files"]["s2t_train_config"]),
        s2t_model_file=str(snap / meta["files"]["s2t_model_file"]),
        device=device,
        lang_sym=tag,
        task_sym="<pr>",
        ctc_weight=0.0,
        beam_size=beam_size,
    )
    m.nbest = nbest
    return m


def preprocess(wav, sr, min_sec=1.0):
    """Returns mono float32 at 16 kHz, zero-padded to ``min_sec``."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    wav = audio.resample(wav, sr, SR)
    floor = int(SR * min_sec)
    return np.pad(wav, (0, floor - len(wav))) if len(wav) < floor else wav


def blocks(model):
    return model.s2t_model.encoder.encoders


def n_blocks(model):
    return len(blocks(model))


def n_frames(n_samples):
    """Returns the encoder frames for ``n_samples`` of 16 kHz audio."""
    return max(1, int(np.floor(n_samples / (FRAME_SEC * SR) - 0.5)))


def encode(model, wav, sr=SR, layers=None, want_ctc=True):
    """Encodes a clip.

    Returns:
      ``{"H": (L, T, D), "layers", "n_frames", "ctc": (T, V) or None}``; layer
      -1 is the embedding, ``b`` the output of block ``b``, ``n_blocks`` the
      final output.
    """
    import torch

    m = model.s2t_model
    nb = len(m.encoder.encoders)
    layers = (
        list(range(-1, nb + 1)) if layers is None else [int(k) for k in layers]
    )
    x = torch.as_tensor(preprocess(wav, sr), device=model.device).unsqueeze(0)
    slens = torch.tensor([x.shape[1]], dtype=torch.long, device=model.device)
    grab = {}
    with torch.no_grad():
        feats, flens = m._extract_feats(x, slens)
        if m.normalize is not None:
            feats, flens = m.normalize(feats, flens)
        if m.preencoder is not None:
            feats, flens = m.preencoder(feats, flens)
        h = m.encoder.embed.register_forward_hook(
            lambda _m, _i, o: grab.update(x=o[0] if isinstance(o, tuple) else o)
        )
        try:
            enc, olens, _ = m.encoder(feats, flens, return_all_hs=True)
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
            logp = m.ctc.log_softmax(final)[0, :t, :].float().cpu().numpy()
    return {
        "H": hid.float().cpu().numpy(),
        "layers": layers,
        "n_frames": t,
        "ctc": logp,
    }


class CTC:
    """Token ids to phones for the CTC head."""

    def __init__(self, model):
        sm = model.s2t_model
        self.tok = list(sm.token_list)
        b = getattr(sm, "blank_id", None)
        self.blank = int(b if b is not None else getattr(sm.ctc, "blank_id", 0))

    def from_logp(self, logp):
        return self.from_ids(ctc.greedy_ids(logp, self.blank))

    def from_ids(self, ids):
        pieces = [
            p
            for p in (self.tok[i] for i in ids)
            if not (p.startswith("<") and p.endswith(">"))
        ]
        return "".join(pieces).replace("▁", " ").replace("/", " ").split()


def parse(raw):
    if "<notimestamps>" in raw:
        raw = raw.split("<notimestamps>", 1)[1]
    return raw.replace("/", " ").split()


class Transcriber:
    """Calls ``Transcriber(decoder)(wav, sr[, tag])`` to get phones.

    ``att_tag`` returns the best non-empty hypothesis of the 5-best list.
    """

    def __init__(self, decoder, device="cuda", model=None):
        self.decoder = decoder
        self.m = model or load(device, nbest=5 if decoder == "att_tag" else 1)
        if decoder == "ctc":
            self.ctc = CTC(self.m)

    def __call__(self, wav, sr, tag=None):
        import torch

        if self.decoder == "ctc":
            out = encode(self.m, wav, sr, layers=[0], want_ctc=True)
            return self.ctc.from_logp(out["ctc"])
        x = torch.from_numpy(np.ascontiguousarray(preprocess(wav, sr)))
        with torch.no_grad():
            if self.decoder == "att":
                res = self.m(x)
                return parse(res[0][0] if res else "")
            hyps = [parse(h[0]) for h in self.m(x, lang_sym=tag)]
        return next((h for h in hyps if h), [])
