"""The KV-skill object: frozen per-layer key/value slot matrices, derived once from skill text."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import torch


@dataclass
class KVSkill:
    K: dict[int, torch.Tensor]
    V: dict[int, torch.Tensor]
    d_s: int
    text: str
    model_name: str
    meta: dict = field(default_factory=dict)

    @property
    def layers(self) -> list[int]:
        return sorted(self.K)

    @property
    def rank(self) -> int:
        return next(iter(self.K.values())).shape[0]

    @property
    def skill_id(self) -> str:
        return hashlib.sha1(self.text.encode()).hexdigest()[:12]

    def to(self, device, dtype=None) -> "KVSkill":
        cast = dict(device=device) | ({"dtype": dtype} if dtype else {})
        return KVSkill(
            K={i: t.to(**cast) for i, t in self.K.items()},
            V={i: t.to(**cast) for i, t in self.V.items()},
            d_s=self.d_s, text=self.text, model_name=self.model_name, meta=self.meta,
        )

    def save(self, path: str) -> None:
        torch.save({"K": {i: t.cpu() for i, t in self.K.items()},
                    "V": {i: t.cpu() for i, t in self.V.items()},
                    "d_s": self.d_s, "text": self.text,
                    "model_name": self.model_name, "meta": self.meta}, path)

    @staticmethod
    def load(path: str) -> "KVSkill":
        d = torch.load(path, map_location="cpu", weights_only=True)
        return KVSkill(**d)
