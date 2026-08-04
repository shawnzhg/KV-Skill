"""Loads a KV-skill into a running model via one forward hook per injection layer."""

from __future__ import annotations

import torch

from kvskill_registration.derive import rms_norm
from kvskill_registration.interface import ModelInterface
from kvskill_registration.skill import KVSkill


class ExternalSkillInjector:
    def __init__(self, model, interface: ModelInterface, read_fp32: bool = True,
                 read_softmax: bool = False, read_temp: float = 12.0):
        self.model = model
        self.itf = interface
        self.read_fp32 = read_fp32
        self.read_softmax = read_softmax
        self.read_temp = read_temp
        self.skill: KVSkill | None = None
        self.enabled = True
        self.gain_scale = 1.0

        self.calib = None
        self.mag_terms: list = []


        self.inject_mode = "all"
        self.tail_k = 0
        self.inject_from: int | None = None
        self._handles = []
        self._attach()

    def load(self, skill: KVSkill) -> None:
        dtype = torch.float32 if self.read_fp32 else next(self.model.parameters()).dtype
        self.skill = skill.to(self.model.device, dtype=dtype)

    def unload(self) -> None:
        self.skill = None

    def _attach(self) -> None:
        from kvskill_registration.backbone_utils import decoder_layers
        blocks = decoder_layers(self.model)
        for li in self.itf.inject_layers:
            layer = blocks[li]

            def hook(mod, args, output, li=li):
                if self.skill is None or not self.enabled:
                    return output
                is_tuple = isinstance(output, tuple)
                h = output[0] if is_tuple else output
                delta = self._branch(h, li).to(h.dtype)
                mask = self._pos_mask(h)
                if mask is not None:
                    delta = delta * mask
                rel = delta.float().norm(dim=-1) / (h.float().norm(dim=-1) + 1e-6)
                self.mag_terms.append(rel.mean())
                h = h + delta
                return (h,) + output[1:] if is_tuple else h

            self._handles.append(layer.register_forward_hook(hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def _pos_mask(self, h: torch.Tensor):
        if self.inject_mode == "all":
            return None
        T = h.shape[1]
        if T == 1:
            return None
        start = self.inject_from if self.inject_from is not None else max(0, T - self.tail_k)
        if start <= 0:
            return None
        if start >= T:
            return torch.zeros(1, T, 1, device=h.device, dtype=h.dtype)
        pos = torch.arange(T, device=h.device)
        return (pos >= start).view(1, T, 1).to(h.dtype)

    def _branch(self, h: torch.Tensor, li: int) -> torch.Tensor:
        hn = rms_norm(h.float())
        q = self.itf.query(hn)
        K = self.skill.K[li]
        V = self.skill.V[li]
        a = torch.einsum("btd,rd->btr", q, K)
        if self.read_softmax:
            a = torch.softmax(a * self.read_temp, -1)
        else:
            a = a / (K.shape[0] ** 0.5)
        r = torch.einsum("btr,rd->btd", a, V)
        gcal = 1.0
        if self.calib is not None and li in self.calib:
            r = r * self.calib[li]["scale"]
            gcal = self.calib[li]["gain"]
        g = self.itf.gate(hn, li)
        return self.gain_scale * self.itf.gain(li) * gcal * g * self.itf.write(r)
