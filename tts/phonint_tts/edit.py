"""Forward hooks on the LM's decoder blocks, firing on decode steps only.

CosyVoice3 generates with one prefill forward and then one length-1 forward per
speech token, with a KV cache. A hook here acts on the length-1 forwards: the
rows that emit speech tokens j >= 1. A forward hook on block b sees block b's
output, which equals ``hidden_states[b + 1]`` for b = 0..22; block 23's output
is taken before the final norm, so no edit is applied there.

Edits, each on the row as it arrives at the block:
  * ``("set", A, B, c)``: ``h <- h - ((h - c) B) A^T``, the subspace
    coordinates ``B^T h`` land on those of ``c`` (``B^T A = I``);
  * ``("shift", v)``: ``h <- h + v``.
"""

import numpy as np
import torch

D = 896
EDIT_BLOCKS = tuple(range(23))


class DecodeEdit:
    """A disarmed-by-default edit on one block.

    Every firing records the row norm before the edit (``norm``) and the size
    of the edit (``disp``).
    """

    def __init__(self, module, block):
        self.block = int(block)
        self.state = None
        self.n_fired = 0
        self.disp, self.norm = [], []
        self._cache = None
        self._handle = module.register_forward_hook(self._hook)

    def arm(self, edit):
        kind = edit[0]
        if kind == "set":
            A, B, c = (np.asarray(x, dtype=np.float64) for x in edit[1:])
            if A.shape != B.shape or A.shape[0] != D or c.shape != (D,):
                raise ValueError(
                    f"L{self.block}: A {A.shape}, B {B.shape}, c {c.shape}"
                )
            self.state = {"kind": "set", "A": A, "B": B, "c": c}
        elif kind == "shift":
            v = np.asarray(edit[1], dtype=np.float64)
            if v.shape != (D,):
                raise ValueError(f"L{self.block}: shift {v.shape}")
            self.state = {"kind": "shift", "v": v}
        else:
            raise ValueError(kind)
        self.n_fired = 0
        self.disp, self.norm = [], []
        self._cache = None

    def disarm(self):
        self.state = None
        self._cache = None

    def close(self):
        self._handle.remove()
        self.disarm()

    def dose(self):
        """Mean over firings of ``|edit| / |h|``."""
        if not self.disp:
            return None
        pairs = zip(self.disp, self.norm, strict=True)
        return float(np.mean([d / (n + 1e-9) for d, n in pairs]))

    def _hook(self, _mod, _inp, out):
        st = self.state
        if st is None:
            return
        if torch.is_grad_enabled():
            raise RuntimeError("DecodeEdit fired with grad mode enabled")
        h = out[0] if isinstance(out, tuple) else out
        if h.dim() != 3 or h.shape[0] != 1 or h.shape[2] != D:
            raise RuntimeError(f"L{self.block}: block output {tuple(h.shape)}")
        if h.shape[1] != 1:
            return
        if self._cache is None or self._cache[0] != (h.device, h.dtype):
            t = {
                k: torch.as_tensor(v, dtype=h.dtype, device=h.device)
                for k, v in st.items()
                if k != "kind"
            }
            self._cache = ((h.device, h.dtype), t)
        t = self._cache[1]
        v = h[0, 0:1, :]
        self.norm.append(float(torch.linalg.vector_norm(v, dim=1).mean()))
        if st["kind"] == "set":
            delta = ((v - t["c"]) @ t["B"]) @ t["A"].T
            self.disp.append(
                float(torch.linalg.vector_norm(delta, dim=1).mean())
            )
            v -= delta
        else:
            self.disp.append(float(torch.linalg.vector_norm(t["v"])))
            v += t["v"]
        self.n_fired += 1


class MeanRecorder:
    """Averages one block's output over the length-1 forwards while on."""

    def __init__(self, module, block):
        self.block = int(block)
        self.on, self.sum, self.n = False, None, 0
        self._handle = module.register_forward_hook(self._hook)

    def start(self):
        self.on, self.sum, self.n = True, None, 0

    def stop(self):
        self.on = False
        if self.n < 1:
            raise RuntimeError(f"L{self.block}: no decode step recorded")
        return (self.sum / self.n).cpu().numpy(), self.n

    def close(self):
        self._handle.remove()

    def _hook(self, _mod, _inp, out):
        if not self.on:
            return
        h = out[0] if isinstance(out, tuple) else out
        if h.dim() != 3 or h.shape[0] != 1 or h.shape[1] != 1:
            return
        v = h[0, 0].to(torch.float64)
        self.sum = v.clone() if self.sum is None else self.sum + v
        self.n += 1


def install(tts, blocks=EDIT_BLOCKS, cls=DecodeEdit):
    """Returns ``{block: hook}``, disarmed."""
    layers = tts.blocks()
    return {int(b): cls(layers[int(b)], b) for b in blocks}


def arm_all(hooks, edits):
    """Arms each hook with ``edits[block]``."""
    for b, h in hooks.items():
        h.arm(edits[b])


def disarm_all(hooks):
    for h in hooks.values():
        h.disarm()


def close_all(hooks):
    for h in hooks.values():
        h.close()
