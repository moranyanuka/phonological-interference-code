"""Windowed language estimation (WLE) and the sliding-window baseline.

Each frame's language-subspace coordinates are replaced with those computed
from a short window around it:

1. Encode the recording in windows of ``width`` seconds at half-width hops.
   Each frame takes its coordinates from the window in which it lies farthest
   from a cut edge. A recording no longer than one window is one window.
2. Encode the whole recording; at each edited block set
   ``h <- h - A (B^T h - B^T h_window)``.

The sliding window (`Window`) instead decodes every frame from its window,
with no full pass.

WLE works for the languages its basis was fitted on (`subspace.LANGS` for the
released bases). Other languages need a new basis: `subspace.fit_whitened`.

Example:
  m = xeus.load()
  with wle.WLE(xeus, m, subspace.load_blocks("xeus")) as w:
      phones = w.transcribe(wav, sr)
"""

import numpy as np

from phonint import audio
from phonint import ctc
from phonint import edit
from phonint import subspace

ARMS = ("wle", "window", "random", "oracle", "oracle_random")
CLASS = {
    "en": "English",
    "de": "german",
    "es": "es",
    "fr": "fr",
    "hi": "hi_in",
    "it": "italian",
    "ko": "ko_kr",
}
INDO_EUROPEAN = (
    "English",
    "el_gr",
    "es",
    "fr",
    "german",
    "hi_in",
    "italian",
    "pl_pl",
)


def _subsets():
    langs = subspace.LANGS
    cs7 = set(CLASS.values())
    out = {
        "cs7": [x for x in langs if x in cs7],
        "ie8": [x for x in langs if x in INDO_EUROPEAN],
        "nonie8": [x for x in langs if x not in INDO_EUROPEAN],
        "other9": [x for x in langs if x not in cs7],
    }
    for code in ("de", "es", "fr", "hi", "it", "ko"):
        out[f"minus_{code}"] = [x for x in langs if x != CLASS[code]]
        out[f"minus_en_{code}"] = [
            x for x in langs if x not in ("English", CLASS[code])
        ]
    return out


# Language subsets of the 16 for bases fitted on fewer languages.
SUBSETS = _subsets()


def construction(languages=None):
    """The basis construction name for a language subset (None: all 16)."""
    return "whitened" if languages is None else f"whitened-{languages}"


def arm_label(arm, width=2.0, languages=None, rank=subspace.RANK):
    """Names one decode condition, e.g. ``wle_w2`` or ``wle-cs7_w2``."""
    name = arm + (f"-{languages}" if languages else "")
    if arm == "random" and rank != subspace.RANK:
        name += f"-r{rank}"
    return name if arm.startswith("oracle") else f"{name}_w{width:g}"


class _Windowed:
    """Windowed encoding shared by `WLE` and `Window`."""

    def __init__(self, mod, model, width, max_batch):
        import torch

        self.torch, self.mod, self.model = torch, mod, model
        self.width, self.max_batch = float(width), int(max_batch)
        self.blocks = []
        self.collecting, self.coords = False, {}
        if mod.name == "xeus":
            from src.espnet_import import nets_utils  # from the model snapshot

            self.make_pad_mask = nets_utils.make_pad_mask
            self.net = mod.inner(model)
        else:
            self.net = model.s2t_model
        self.decoder = mod.CTC(model)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        pass

    def _device(self):
        if self.mod.name == "xeus":
            return next(self.mod.inner(self.model).parameters()).device
        return self.model.device

    def _encode(self, speech):
        """One forward over a batch of equal-length 16 kHz waveforms."""
        torch, m = self.torch, self.net
        slens = torch.full(
            (speech.shape[0],),
            speech.shape[1],
            dtype=torch.long,
            device=speech.device,
        )
        if self.mod.name == "xeus":
            fe = m.frontend
            if speech.shape[0] > 1 and fe.normalize_audio:
                # The frontend normalizes over the whole batch; do it per row.
                speech = torch.nn.functional.layer_norm(
                    speech, speech.shape[-1:]
                )
                fe.normalize_audio = False
                try:
                    feats, flens = m._apply_preprocessing(speech, slens)
                finally:
                    fe.normalize_audio = True
            else:
                feats, flens = m._apply_preprocessing(speech, slens)
            mask = self.make_pad_mask(flens).to(feats.device)
            enc, olens, _ = m.encoder(feats, flens, masks=mask)
        else:
            feats, flens = m._extract_feats(speech, slens)
            if m.normalize is not None:
                feats, flens = m.normalize(feats, flens)
            if m.preencoder is not None:
                feats, flens = m.preencoder(feats, flens)
            enc, olens, _ = m.encoder(feats, flens)
        return (enc[0] if isinstance(enc, tuple) else enc), olens

    def _window_input(self, wav16):
        if self.mod.name == "powsm":
            return self.mod.preprocess(wav16, 16000)
        return wav16

    def n_frames(self, wav, sr):
        """Encoder frames of the full pass over ``wav``."""
        return self.mod.n_frames(len(self.mod.preprocess(wav, sr)))

    def segments(self, n):
        """Window ``(start, end)`` samples for ``n`` samples at 16 kHz."""
        fs, sr = float(self.mod.FRAME_SEC), 16000
        win = int(round(int(round(self.width / fs)) * fs * sr))
        hop = int(round(max(1, int(round(self.width / 2 / fs))) * fs * sr))
        if n <= win:
            return [(0, n)]
        fsamp = int(round(fs * sr))
        starts, s = [], 0
        while s + win < n:
            starts.append(s)
            s += hop
        tail = ((n - win) // fsamp) * fsamp
        if not starts or tail > starts[-1]:
            starts.append(tail)
        last = len(starts) - 1
        return [
            (lo, n if i == last else lo + win) for i, lo in enumerate(starts)
        ]

    def _windows(self, wav16, want_ids=False):
        """Encodes every window.

        Returns:
          ``(local, flat)``: per window ``(n_frames, {block: coords}, ids)``,
          and for each frame of the full grid its row in the concatenated
          windows.
        """
        torch, mod = self.torch, self.mod
        fs, sr = float(mod.FRAME_SEC), 16000
        n = len(wav16)
        t = mod.n_frames(n)
        fsamp = int(round(fs * sr))
        segs = self.segments(n)

        groups = {}
        for i, (lo, hi) in enumerate(segs):
            groups.setdefault(hi - lo, []).append(i)
        local = [None] * len(segs)
        self.collecting = True
        try:
            with torch.no_grad():
                for idx in groups.values():
                    for j in range(0, len(idx), self.max_batch):
                        chunk = idx[j : j + self.max_batch]
                        x = np.stack(
                            [
                                self._window_input(
                                    wav16[segs[i][0] : segs[i][1]]
                                )
                                for i in chunk
                            ]
                        )
                        x = torch.as_tensor(
                            x, dtype=torch.float32, device=self._device()
                        )
                        self.coords = {}
                        final, olens = self._encode(x)
                        ids = None
                        if want_ids:
                            ids = self.net.ctc.log_softmax(final).argmax(-1)
                        for r, i in enumerate(chunk):
                            local[i] = (
                                int(olens[r].item()),
                                {b: self.coords[b][r] for b in self.blocks},
                                None if ids is None else ids[r],
                            )
        finally:
            self.collecting, self.coords = False, {}

        best = np.full(t, -np.inf)
        pack = np.full(t, -1, dtype=np.int64)
        loc = np.full(t, -1, dtype=np.int64)
        for i, (lo, hi) in enumerate(segs):
            keep = min(local[i][0], mod.n_frames(hi - lo))
            g = np.arange(lo // fsamp, lo // fsamp + keep)
            ok = (g >= 0) & (g <= t - 1)
            if (~ok).sum() > 1:
                raise RuntimeError(
                    f"Window {i} maps frames off the frame grid."
                )
            g, li = g[ok], np.arange(keep)[ok]
            c = (g + 0.5) * fs
            dl = np.full(len(g), np.inf) if lo == 0 else c - lo / sr
            dr = np.full(len(g), np.inf) if hi >= n else hi / sr - c
            sc = np.minimum(dl, dr)
            better = sc > best[g]
            best[g[better]] = sc[better]
            pack[g[better]] = i
            loc[g[better]] = li[better]
        miss = np.flatnonzero(pack < 0)
        if len(miss):
            if len(miss) > 1 or int(miss[0]) != t - 1:
                raise RuntimeError(f"{len(miss)} frames are in no window.")
            pack[miss] = len(segs) - 1
            loc[miss] = (
                min(local[-1][0], mod.n_frames(segs[-1][1] - segs[-1][0])) - 1
            )
        offs = np.cumsum([0] + [local[i][0] for i in range(len(segs))])[:-1]
        return local, offs[pack] + loc


class Window(_Windowed):
    """The sliding-window baseline for one recognizer.

    Args:
      mod: The model module (`models.powsm` or `models.xeus`).
      model: The loaded model.
      width: Window width in seconds.
      max_batch: Windows per forward pass.
    """

    def __init__(self, mod, model, width=2.0, max_batch=8):
        super().__init__(mod, model, width, max_batch)

    def ids(self, wav, sr):
        """Per-frame ids; the windows read the waveform resampled by librosa."""
        local, flat = self._windows(
            audio.resample(wav, sr, 16000), want_ids=True
        )
        cat = self.torch.cat([lc[2][: lc[0]] for lc in local], 0)
        return cat[self.torch.as_tensor(flat, device=cat.device)].cpu().numpy()

    def transcribe(self, wav, sr):
        """Returns the phones under the sliding window."""
        ids = ctc.collapse(self.ids(wav, sr), self.decoder.blank)
        return self.decoder.from_ids(ids)


class WLE(_Windowed):
    """WLE for one recognizer (`models.powsm` or `models.xeus`).

    Args:
      mod: The model module.
      model: The loaded model.
      bases: ``{block: (A, B)}``, e.g. from `subspace.load_blocks`.
      width: Window width in seconds.
      max_batch: Windows per forward pass.
    """

    def __init__(self, mod, model, bases, width=2.0, max_batch=8):
        super().__init__(mod, model, width, max_batch)
        torch = self.torch
        self.blocks = sorted(int(b) for b in bases)
        dev = self._device()

        def tensor(x):
            return torch.as_tensor(
                np.asarray(x), dtype=torch.float32, device=dev
            )

        self.A = {b: tensor(bases[b][0]) for b in self.blocks}
        self.B = {b: tensor(bases[b][1]) for b in self.blocks}
        mods = mod.blocks(model)
        self.edits = {b: edit.Edit(mods[b]) for b in self.blocks}
        self._hooks = [
            mods[b].register_forward_hook(self._collector(b))
            for b in self.blocks
        ]

    def close(self):
        for e in self.edits.values():
            e.close()
        for h in self._hooks:
            h.remove()

    def _collector(self, b):
        def hook(_m, _i, out):
            if self.collecting:
                h = out[0] if isinstance(out, tuple) else out
                h = h[0] if isinstance(h, tuple) else h
                self.coords[b] = h @ self.B[b]

        return hook

    def ctc_ids(self, wav, sr):
        """Per-frame argmax ids of the full recording under the armed edits."""
        torch = self.torch
        x = self.mod.preprocess(wav, sr)
        x = torch.as_tensor(x, dtype=torch.float32, device=self._device())
        with torch.no_grad():
            final, olens = self._encode(x.unsqueeze(0))
            t = int(olens[0].item())
            logp = self.net.ctc.log_softmax(final)[0, :t, :]
            return logp.argmax(-1).cpu().numpy()

    def targets(self, wav16):
        """Window coordinates ``{block: (T, k)}``."""
        local, flat = self._windows(wav16)
        flat = self.torch.as_tensor(flat, device=self._device())
        return {
            b: self.torch.cat([lc[1][b][: lc[0]] for lc in local], 0)[flat]
            for b in self.blocks
        }

    def _armed_ids(self, wav, sr, arm):
        for b in self.blocks:
            arm(b)
        try:
            ids = self.ctc_ids(wav, sr)
        finally:
            for b in self.blocks:
                self.edits[b].disarm()
        fired = sum(self.edits[b].n_fired for b in self.blocks)
        if fired != len(self.blocks):
            raise RuntimeError(f"{fired} of {len(self.blocks)} edits fired.")
        return ids

    def ids(self, wav, sr):
        """Per-frame ids under WLE.

        The windows read the recording resampled with librosa; the full pass
        uses the model's own preprocessing of the original waveform.
        """
        tg = self.targets(audio.resample(wav, sr, 16000))
        return self._armed_ids(
            wav,
            sr,
            lambda b: self.edits[b].arm_coords(self.A[b], self.B[b], tg[b]),
        )

    def transcribe(self, wav, sr):
        """Returns the phones under WLE."""
        ids = ctc.collapse(self.ids(wav, sr), self.decoder.blank)
        return self.decoder.from_ids(ids)

    def transcribe_targets(self, wav, sr, H):
        """Returns phones with each frame set to ``H[b]`` (T, D) per block.

        With each frame's own language's centroid (`Oracle`) this is the
        oracle.
        """
        ids = self._armed_ids(
            wav,
            sr,
            lambda b: self.edits[b].arm_target(self.A[b], self.B[b], H[b]),
        )
        return self.decoder.from_ids(ctc.collapse(ids, self.decoder.blank))


def frame_languages(runs, n_frames, frame_sec):
    """Each frame's language from ``[(t0, t1, lang)]`` runs.

    Two runs meet at the midpoint of the gap between them.
    """
    sp = [(float(a), float(b), str(c)) for a, b, c in runs]
    cuts = np.asarray(
        [0.5 * (a[1] + b[0]) for a, b in zip(sp[:-1], sp[1:], strict=True)]
    )
    centres = (np.arange(int(n_frames)) + 0.5) * float(frame_sec)
    return [sp[i][2] for i in np.searchsorted(cuts, centres, side="right")]


class Oracle:
    """Targets at the centroid of each frame's known language.

    Args:
      mod: The model module.
      blocks: The edited blocks.
      root: The bases root (default ``$PI_DATA/release``).
    """

    def __init__(self, mod, blocks, root=None):
        self.frame_sec = float(mod.FRAME_SEC)
        self.C = {}
        for b in blocks:
            basis = subspace.load(mod.name, b, root=root)
            self.C[b] = {c: basis.centroid(c) for c in basis.classes}

    def targets(self, runs, n_frames):
        """``{block: (T, D)}`` for ``[(t0, t1, class)]`` runs in time order."""
        lab = frame_languages(runs, n_frames, self.frame_sec)
        return {
            b: np.stack([c[x] for x in lab]).astype(np.float32)
            for b, c in self.C.items()
        }


class Condition:
    """One decode condition, ``transcribe(wav, sr, runs=None)``.

    Args:
      mod: The model module (`models.powsm` or `models.xeus`).
      model: The loaded model.
      arm: One of `ARMS`. ``random`` and ``oracle_random`` edit through a
        random orthonormal basis of the same rank.
      width: Window width in seconds (not used by the oracle arms).
      languages: A key of `SUBSETS` for a basis fitted on those languages; its
        rank is one less than their number.
      rank: The rank (default 15, or the subset's full rank).
      root: The bases root (default ``$PI_DATA/release``).
    """

    def __init__(
        self,
        mod,
        model,
        arm,
        width=2.0,
        languages=None,
        rank=None,
        root=None,
    ):
        if arm not in ARMS:
            raise SystemExit(f"Unknown arm {arm!r}; expected one of {ARMS}.")
        self.arm, self.oracle = arm, None
        if arm == "window":
            self.w = Window(mod, model, width)
            return
        if rank is None:
            rank = len(SUBSETS[languages]) - 1 if languages else subspace.RANK
        if arm.endswith("random"):
            bases = subspace.random_blocks(mod.name, rank, seed=1)
        else:
            bases = subspace.load_blocks(
                mod.name, rank, construction=construction(languages), root=root
            )
        self.w = WLE(mod, model, bases, width)
        if arm.startswith("oracle"):
            self.oracle = Oracle(mod, self.w.blocks, root)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.w.close()

    def n_windows(self, wav, sr):
        """Windows a recording is encoded in (None for the oracle arms)."""
        if self.oracle is not None:
            return None
        return len(self.w.segments(len(audio.resample(wav, sr, 16000))))

    def transcribe(self, wav, sr, runs=None):
        """Phones; ``runs`` are ``[(t0, t1, class)]`` for the oracle arms."""
        if self.oracle is None:
            return self.w.transcribe(wav, sr)
        H = self.oracle.targets(runs, self.w.n_frames(wav, sr))
        return self.w.transcribe_targets(wav, sr, H)
