"""In-place edits of an encoder block's output through a forward hook.

An `Edit` is an exact identity until armed:

* ``arm_target(A, B, H)``: ``h <- h - ((h - H) B) A^T``; ``H`` is one vector
  (a centroid, or the mean of all centroids) or one row per frame.
* ``arm_coords(A, B, c)``: ``h <- h - (h B - c) A^T``; ``c`` holds target
  coordinates per frame.
* ``arm_shift(v)``: ``h <- h + v``.
"""

import numpy as np


class Edit:
    """One hook on one block."""

    def __init__(self, module):
        self.state = None
        self.n_fired = 0
        self.disp = None
        self._cache = None
        self._handle = module.register_forward_hook(self._hook)

    def arm_target(self, A, B, H):
        self._arm("target", A=A, B=B, H=H)

    def arm_coords(self, A, B, c):
        self._arm("coords", A=A, B=B, c=c)

    def arm_shift(self, v):
        self._arm("shift", v=v)

    def _arm(self, mode, **arrays):
        self.state = {"mode": mode, **arrays}
        self._cache = None
        self.n_fired = 0
        self.disp = None

    def disarm(self):
        self.state = None
        self._cache = None

    def close(self):
        self._handle.remove()
        self.disarm()

    def _tensors(self, h):
        import torch

        if self._cache is None or self._cache[0] != (h.device, h.dtype):
            t = {
                k: (
                    v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))
                ).to(device=h.device, dtype=h.dtype)
                for k, v in self.state.items()
                if k != "mode"
            }
            self._cache = ((h.device, h.dtype), t)
        return self._cache[1]

    def _hook(self, _mod, _inp, out):
        if self.state is None:
            return
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("Edits are in place; run under torch.no_grad().")
        h = out[0] if isinstance(out, tuple) else out
        if isinstance(h, tuple):
            h = h[0]
        if h.dim() != 3 or h.shape[0] != 1:
            raise RuntimeError(
                f"Expected a (1, T, D) output, got {tuple(h.shape)}."
            )
        t = self._tensors(h)
        mode = self.state["mode"]
        per_frame = mode == "coords" or (mode == "target" and t["H"].dim() == 2)
        if per_frame:
            n = (t["c"] if mode == "coords" else t["H"]).shape[0]
            if h.shape[1] != n:
                raise RuntimeError(
                    f"Target has {n} frames, output {h.shape[1]}."
                )
            v = h[0, :n, :]
        else:
            v = h[0]
        if mode == "target":
            delta = ((v - t["H"]) @ t["B"]) @ t["A"].T
        elif mode == "coords":
            delta = (v @ t["B"] - t["c"]) @ t["A"].T
        else:
            delta = -t["v"]
        self.disp = float(torch.linalg.vector_norm(delta, dim=-1).mean())
        v -= delta
        self.n_fired += 1


class WindowEdit(Edit):
    """An `Edit` of the first ``n_valid`` frames, computed in float32.

    For Whisper, whose fp16 encoder window holds padding after the clip: the
    edit is computed in float32 and written back in the block's dtype. Only
    ``arm_target`` with one target vector and ``arm_shift`` are supported.
    """

    def __init__(self, module):
        super().__init__(module)
        self.n_valid = None

    def _tensors(self, h):
        import torch

        if self._cache is None or self._cache[0] != h.device:
            t = {
                k: torch.as_tensor(np.asarray(v)).to(
                    device=h.device, dtype=torch.float32
                )
                for k, v in self.state.items()
                if k != "mode"
            }
            self._cache = (h.device, t)
        return self._cache[1]

    def _hook(self, _mod, _inp, out):
        if self.state is None:
            return
        import torch

        if torch.is_grad_enabled():
            raise RuntimeError("Edits are in place; run under torch.no_grad().")
        h = out
        if h.dim() != 3 or h.shape[0] != 1:
            raise RuntimeError(
                f"Expected a (1, T, D) output, got {tuple(h.shape)}."
            )
        n = h.shape[1] if self.n_valid is None else int(self.n_valid)
        t = self._tensors(h)
        v = h[0, :n]
        x = v.float()
        if self.state["mode"] == "target":
            delta = ((x - t["H"]) @ t["B"]) @ t["A"].T
            self.disp = float(torch.linalg.vector_norm(delta, dim=1).mean())
            v.copy_((x - delta).to(v.dtype))
        elif self.state["mode"] == "shift":
            self.disp = float(torch.linalg.vector_norm(t["v"]))
            v.copy_((x + t["v"]).to(v.dtype))
        else:
            raise RuntimeError("WindowEdit supports target and shift edits.")
        self.n_fired += 1
