"""Speech-token generation, whole or in chunks, and the vocoder.

Sampling is CosyVoice3's (top-k 25), seeded once per generation with
``torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)``. A generation
may emit at most 20 tokens per input phoneme. CosyVoice3's ``min_len`` does not
act on this LM (its ``ignore_eos`` masks a token that never ends generation);
a whole-input generation keeps that behaviour, and a chunked generation
enforces the 2-tokens-per-phoneme minimum from its second chunk on.
"""

import contextlib
import uuid

import numpy as np
import torch

from phonint_tts import edit as edit_lib
from phonint_tts import model as model_lib

TOP_K = 25
MIN_TOK_PER_PHONE = 2
MAX_TOK_PER_PHONE = 20


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _feats_t(tts, feats):
    return torch.tensor(
        np.asarray(feats, dtype=np.float32), dtype=torch.float32, device=tts.dev
    )


def prefix(tts, feats, tokens=()):
    """``[sos] + proj(feats) + [task] + speech_embedding(tokens)``."""
    n = len(feats)
    parts = [tts.sos, tts.proj(_feats_t(tts, feats)).view(1, n, -1), tts.task]
    if len(tokens):
        parts.append(
            tts.lm.speech_embedding(
                torch.tensor(list(tokens), dtype=torch.long, device=tts.dev)
            ).view(1, -1, model_lib.D)
        )
    return torch.cat(parts, dim=1)


class enforce_min_len(contextlib.AbstractContextManager):  # noqa: N801
    """Makes ``ignore_eos`` mask this LM's stop tokens while active."""

    def __init__(self, lm, active=True):
        self.lm, self.active, self.orig = lm, active, None

    def __enter__(self):
        if not self.active:
            return self
        self.orig = self.lm.sampling_ids
        idx = torch.as_tensor(list(self.lm.stop_token_ids), dtype=torch.long)
        orig = self.orig

        def patched(weighted_scores, decoded_tokens, sampling, ignore_eos=True):
            if ignore_eos:
                weighted_scores.index_fill_(
                    0, idx.to(weighted_scores.device), -float("inf")
                )
            return orig(
                weighted_scores, decoded_tokens, sampling, ignore_eos=ignore_eos
            )

        self.lm.sampling_ids = patched
        return self

    def __exit__(self, *exc):
        if self.orig is not None:
            self.lm.sampling_ids = self.orig
        self.orig = None
        return False


def _sample(tts, x, n_phones, min_len=False):
    with enforce_min_len(tts.lm, active=min_len):
        return [
            int(t)
            for t in tts.lm.inference_wrapper(
                x,
                TOP_K,
                min_len=MIN_TOK_PER_PHONE * n_phones,
                max_len=MAX_TOK_PER_PHONE * n_phones,
                uuid="x",
            )
        ]


def generate(tts, feats, seed):
    """Speech tokens for the whole input."""
    with torch.inference_mode():
        x = prefix(tts, feats)
        seed_all(seed)
        return _sample(tts, x, len(feats))


def vocode(tts, tokens):
    """Returns the waveform (float32, ``tts.sample_rate``) for speech tokens."""
    with torch.inference_mode():
        uid = str(uuid.uuid1())
        tts.m.model.hift_cache_dict[uid] = None
        sp = tts.m.model.token2wav(
            token=torch.tensor(tokens, dtype=torch.int32).unsqueeze(0),
            prompt_token=tts.prompt["flow_prompt_speech_token"],
            prompt_feat=tts.prompt["prompt_speech_feat"],
            embedding=tts.prompt["flow_embedding"],
            token_offset=0,
            uuid=uid,
            finalize=True,
        )
        tts.m.model.hift_cache_dict.pop(uid)
    return sp[0].cpu().numpy()


def estimate(tts, recorders, feats, seed):
    """Block means over a generation from ``feats`` alone, unedited.

    The generation runs on its own random stream, so the caller's draws are
    unchanged.

    Returns:
      ``({block: mean vector}, n_tokens)``.
    """
    with torch.random.fork_rng(devices=[torch.device(tts.dev)]):
        seed_all(seed)
        x = prefix(tts, feats)
        for r in recorders.values():
            r.start()
        out = _sample(tts, x, len(feats), min_len=True)
        got = {b: r.stop() for b, r in recorders.items()}
    if len({n for _, n in got.values()}) != 1:
        raise RuntimeError("recorders disagree on the step count")
    return {b: m for b, (m, _) in got.items()}, len(out)


def generate_chunked(tts, feats, chunks, seed, hooks=None, edits=None):
    """Generates chunk by chunk, each in the context of everything before it.

    Chunk i is generated from the phonemes up to its end and every token of
    the chunks before it, with as many tokens as its own phonemes allow.

    Args:
      tts: A loaded `model.TTS`.
      feats: (n, 24) features of the whole input.
      chunks: ``[(lo, hi)]`` tiling ``[0, n)``.
      seed: Seeded once, before the first chunk.
      hooks: ``{block: edit.DecodeEdit}``, disarmed.
      edits: ``fn(i) -> {block: edit} or None``, called before chunk i; the
        hooks are armed with its result for that chunk. Chunk 0 is never edited.

    Returns:
      ``(tokens, per_chunk)``; ``per_chunk[i]`` holds ``n_tokens``,
      ``hit_max``, ``edited`` and, when edited, each block's ``dose``.
    """
    if [lo for lo, _ in chunks] != [0] + [hi for _, hi in chunks[:-1]]:
        raise ValueError(f"chunks {chunks} do not tile the input")
    if chunks[-1][1] != len(feats):
        raise ValueError("chunks do not cover the input")
    hooks = hooks or {}
    edit_lib.disarm_all(hooks)
    tokens, per = [], []
    seed_all(seed)
    with torch.inference_mode():
        for i, (lo, hi) in enumerate(chunks):
            e = edits(i) if (edits is not None and i >= 1) else None
            x = prefix(tts, feats[:hi], tokens)
            if e is not None:
                edit_lib.arm_all(hooks, e)
            out = _sample(tts, x, hi - lo, min_len=i >= 1)
            rec = {
                "n_tokens": len(out),
                "hit_max": len(out) >= MAX_TOK_PER_PHONE * (hi - lo),
                "edited": e is not None,
            }
            if e is not None:
                if any(h.n_fired == 0 for h in hooks.values()):
                    raise RuntimeError(f"chunk {i}: an edit never fired")
                rec["dose"] = {str(b): h.dose() for b, h in hooks.items()}
                edit_lib.disarm_all(hooks)
            per.append(rec)
            tokens += out
    return tokens, per


def save_wav(path, wav, sr):
    """Writes 16-bit PCM, the format of every stored generation."""
    import pathlib

    import torchaudio

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(path), torch.from_numpy(wav).view(1, -1), sr)
    return path
