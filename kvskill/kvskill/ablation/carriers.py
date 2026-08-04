"""Parameter carriers for the ablation: KV-Skill, soft prefix, prefix-KV and LoRA."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kvskill.hf.batching import _logprobs_from_hidden, _pad_batch
from kvskill.runtime import batched_logprobs, generate_batch


def clip_frobenius_(params, max_norm: float) -> float:
    mx = 0.0
    for t in params:
        if t.grad is not None:
            n = t.grad.norm()
            mx = max(mx, float(n))
            t.grad.mul_((max_norm / (n + 1e-12)).clamp(max=1.0))
    return mx


def theta_budget(flex, d_s: int = 256, r: int = 32) -> int:
    d = flex.dims
    return 2 * d_s * d.d_m + 2 * d_s * r + d.d_m + len(d.depths())


def probe_kv_geometry(flex, layer_idx: int):
    from transformers import DynamicCache

    tok = flex.tokenizer
    tid = tok.bos_token_id if tok.bos_token_id is not None else (
        tok.eos_token_id if tok.eos_token_id is not None else 0)
    cache = DynamicCache(config=flex.model.config)
    ids = torch.tensor([[int(tid)]], device=flex.device)
    with torch.no_grad():
        flex.model(input_ids=ids, past_key_values=cache, use_cache=True)
    lay = cache.layers[layer_idx]
    k, v = lay.keys, lay.values
    assert k is not None and v is not None, f"layer {layer_idx} cached no KV"
    return int(k.shape[1]), int(k.shape[3]), int(v.shape[3])


def plain_logprobs(flex, prompts, responses, pad_id, *, grad,
                   want_entropy: bool = False, grad_checkpoint: bool = False):
    input_ids, rows, cols, targets = _pad_batch(prompts, responses, pad_id,
                                                flex.device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    ckpt = grad and grad_checkpoint
    if ckpt:

        flex.text_model.train()
    try:
        with ctx:
            hidden = flex.text_model(input_ids=input_ids,
                                     use_cache=False).last_hidden_state
            return _logprobs_from_hidden(hidden, rows, cols, targets,
                                         flex.lm_head, want_entropy=want_entropy)
    finally:
        if ckpt:
            flex.text_model.eval()


class SkillCarrier:

    name = "KV-Skill"

    def __init__(self, flex, artifact_path: str, *, seed: int = 42,
                 gb_lr: float = 1e-3):
        from kvskill.artifact import KVSkillArtifact
        from kvskill.operator import SkillBranch, SkillTheta

        art = KVSkillArtifact.load(artifact_path)
        assert art.meta.get("is_kvskill"), \
            f"{artifact_path} is not a KV-Skill artifact (meta.is_kvskill)"
        mn = getattr(flex, "model_name", "")
        if mn:
            assert art.meta.get("base_model") == mn, (
                f"artifact base_model {art.meta.get('base_model')!r} != "
                f"loaded model {mn!r}")
        self.flex = flex
        self.artifact_path = str(artifact_path)
        self.theta = SkillTheta(art, device=flex.device,
                                    compute_dtype=flex.dtype, seed=seed)
        self.theta.gb_lr = gb_lr
        self.ref = SkillTheta(art, device=flex.device,
                                  compute_dtype=flex.dtype).freeze_()
        self.branch = SkillBranch(flex, self.theta.depths)
        self.v0 = self.theta.V.detach().cpu().clone()

    def trainable(self):
        return self.theta.trainable_params()

    def num_trainable(self) -> int:
        return self.theta.num_trainable()

    def param_groups(self, lr: float):
        return self.theta.param_groups(lr, 1.0, 1.0)

    def clip_grads_(self, max_norm: float) -> float:
        return self.theta.clip_delta_grads_(max_norm)

    def generate(self, prompt_rows, *, eos_ids, pad_id, max_new_tokens,
                 temperature: float, chunk: int = 32):
        self.branch.bind(self.theta)
        return generate_batch(self.flex, prompt_rows=prompt_rows,
                              eos_ids=eos_ids, pad_id=pad_id,
                              max_new_tokens=max_new_tokens,
                              temperature=temperature, chunk=chunk)

    def logprobs(self, prompts, responses, pad_id, *, grad,
                 want_entropy: bool = False, grad_checkpoint: bool = False,
                 ref: bool = False):
        return batched_logprobs(self.flex, self.branch,
                                self.ref if ref else self.theta,
                                prompts, responses, pad_id, grad=grad,
                                want_entropy=want_entropy,
                                grad_checkpoint=grad_checkpoint)

    def stats(self) -> dict:
        from kvskill.rl.losses import effective_rank
        V = self.theta.V.detach().cpu()
        return {"Vnorm": float(V.norm()),
                "dV_norm": float((V - self.v0).norm()),
                "erank_dV": effective_rank(V - self.v0),
                "gate_bias": [round(float(b), 3)
                              for b in self.theta.bl.detach().cpu()],
                "wg_norm": float(self.theta.wg.detach().norm())}

    def save(self, out_dir, *, step: int, extra: dict | None = None):
        self.theta.to_artifact(stage="ablation-rl", rl_step=step,
                               **(extra or {})).save(out_dir)

    @classmethod
    def load(cls, path, flex, **kw):
        return cls(flex, str(path), **kw)


class SoftPrefixCarrier:

    name = "softprefix"

    def __init__(self, flex, *, n_tokens: int = 32, init: str = "random",
                 init_std: float = 0.02, seed: int = 42,
                 seed_text_path: str = "", prefix: torch.Tensor | None = None):
        self.flex = flex
        self.embed = flex.text_model.embed_tokens
        assert isinstance(self.embed, nn.Embedding), type(self.embed)
        self.d_m = int(self.embed.weight.shape[1])
        if int(n_tokens) < 0:
            tgt = theta_budget(flex)
            n_tokens = max(1, round(tgt / self.d_m))
            print(f"[softprefix] param-match: target {tgt:,} / d_m {self.d_m} "
                  f"-> n_tokens={n_tokens} ({n_tokens * self.d_m:,}, dev "
                  f"{100 * (n_tokens * self.d_m - tgt) / tgt:+.3f}%)", flush=True)
        self.n_tokens = int(n_tokens)
        self.init, self.init_std = init, float(init_std)
        self.seed_text_path = seed_text_path
        self.n_seed_tokens = 0
        if prefix is not None:
            P0 = prefix.detach().float()
            assert P0.shape == (self.n_tokens, self.d_m), \
                (tuple(P0.shape), (self.n_tokens, self.d_m))
        elif init == "random":
            g = torch.Generator().manual_seed(seed)
            P0 = torch.randn(self.n_tokens, self.d_m, generator=g) * self.init_std
        elif init == "seed":
            assert seed_text_path, "--prefix_init seed needs the seed text path"
            text = open(seed_text_path).read()
            ids = flex.tokenizer(text, return_tensors="pt").input_ids[0]
            with torch.no_grad():
                emb = self.embed(ids.to(self.embed.weight.device)).float().cpu()
            self.n_seed_tokens = int(emb.shape[0])
            if emb.shape[0] >= self.n_tokens:
                P0 = emb[: self.n_tokens]
            else:
                reps = math.ceil(self.n_tokens / emb.shape[0])
                P0 = emb.repeat(reps, 1)[: self.n_tokens]
        else:
            raise ValueError(f"unknown prefix init {init!r} (random|seed)")

        self.P = (P0.to(device=flex.device, dtype=torch.float32)
                  .clone().requires_grad_(True))
        self.P0 = self.P.detach().clone()


    def trainable(self):
        return [self.P]

    def num_trainable(self) -> int:
        return self.P.numel()

    def param_groups(self, lr: float):
        return [{"params": [self.P], "lr": lr}]

    def clip_grads_(self, max_norm: float) -> float:
        return clip_frobenius_([self.P], max_norm)

    def _embed_rows(self, ids_1d: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.embed(ids_1d)

    @torch.no_grad()
    def generate(self, prompt_rows, *, eos_ids, pad_id, max_new_tokens,
                 temperature: float, chunk: int = 32):
        flex = self.flex
        outs: list[list[int]] = []
        eos_sorted = sorted(eos_ids)
        dev = flex.device
        pad_e = self._embed_rows(torch.tensor([pad_id], device=dev))[0]
        pre = self.P.detach().to(flex.dtype)
        n = self.n_tokens
        for i in range(0, len(prompt_rows), chunk):
            rows = prompt_rows[i:i + chunk]
            m, L = len(rows), max(len(r) for r in rows)
            emb = torch.empty(m, n + L, self.d_m, device=dev, dtype=flex.dtype)
            mask = torch.zeros(m, n + L, dtype=torch.long, device=dev)
            for j, r in enumerate(rows):
                k = L - len(r)
                emb[j, :k] = pad_e
                emb[j, k:k + n] = pre
                emb[j, k + n:] = self._embed_rows(
                    torch.tensor(r, dtype=torch.long, device=dev))
                mask[j, k:] = 1
            gen = flex.model.generate(
                inputs_embeds=emb, attention_mask=mask,
                do_sample=temperature > 0, temperature=max(temperature, 1e-6),
                top_p=1.0, top_k=0, max_new_tokens=max_new_tokens,
                pad_token_id=pad_id, eos_token_id=eos_sorted)
            for j in range(m):
                resp = gen[j].tolist()
                for k2, t in enumerate(resp):
                    if t in eos_ids:
                        resp = resp[:k2]
                        break
                else:
                    while resp and resp[-1] == pad_id:
                        resp.pop()
                outs.append(resp)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return outs

    def logprobs(self, prompts, responses, pad_id, *, grad,
                 want_entropy: bool = False, grad_checkpoint: bool = False,
                 ref: bool = False):
        flex = self.flex
        input_ids, rows, cols, targets = _pad_batch(prompts, responses, pad_id,
                                                    flex.device)
        m = input_ids.shape[0]
        ctx = torch.enable_grad() if grad else torch.no_grad()
        ckpt = grad and grad_checkpoint
        if ckpt:
            flex.text_model.train()
        try:
            with ctx:
                tok = self.embed(input_ids)
                P = self.P0 if ref else self.P
                pre = P.to(flex.dtype).unsqueeze(0).expand(m, -1, -1)
                if ref or not grad:
                    pre = pre.detach()
                hidden = flex.text_model(
                    inputs_embeds=torch.cat([pre, tok], dim=1),
                    use_cache=False).last_hidden_state
                return _logprobs_from_hidden(hidden, rows,
                                             cols + self.n_tokens, targets,
                                             flex.lm_head,
                                             want_entropy=want_entropy)
        finally:
            if ckpt:
                flex.text_model.eval()

    def stats(self) -> dict:
        P = self.P.detach()
        return {"Pnorm": float(P.norm()),
                "dP_norm": float((P - self.P0).norm())}

    def save(self, out_dir, *, step: int, extra: dict | None = None):
        from safetensors.torch import save_file
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        save_file({"prefix": self.P.detach().float().cpu().contiguous()},
                  str(p / "tensors.safetensors"))
        meta = dict(carrier=self.name, stage="ablation-rl", rl_step=step,
                    base_model=getattr(self.flex, "model_name", ""),
                    n_tokens=self.n_tokens, d_m=self.d_m,
                    prefix_init=self.init, init_std=self.init_std,
                    seed_text=self.seed_text_path,
                    n_seed_tokens=self.n_seed_tokens,
                    n_params=self.num_trainable(), **(extra or {}))
        (p / "meta.json").write_text(json.dumps(meta, indent=2,
                                                ensure_ascii=False))

    @classmethod
    def load(cls, path, flex):
        from safetensors.torch import load_file
        meta = json.loads((Path(path) / "meta.json").read_text())
        assert meta.get("carrier") == cls.name, meta.get("carrier")
        mn = getattr(flex, "model_name", "")
        if mn and meta.get("base_model"):
            assert meta["base_model"] == mn, (meta["base_model"], mn)
        t = load_file(str(Path(path) / "tensors.safetensors"))["prefix"]
        return cls(flex, n_tokens=t.shape[0],
                   init=meta.get("prefix_init", "random"),
                   init_std=meta.get("init_std", 0.02),
                   seed_text_path=meta.get("seed_text", ""), prefix=t)


class LoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, r: int, alpha: float, generator=None):
        super().__init__()
        assert isinstance(base, nn.Linear), type(base)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f, out_f = base.in_features, base.out_features
        self.r, self.alpha = int(r), float(alpha)
        self.scaling = self.alpha / self.r
        dev = base.weight.device
        A = torch.randn(self.r, in_f, generator=generator) / (in_f ** 0.5)
        self.lora_A = nn.Parameter(A.to(device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, self.r, device=dev,
                                               dtype=torch.float32))
        self.register_buffer("ref_A", self.lora_A.detach().clone(),
                             persistent=False)
        self.register_buffer("ref_B", self.lora_B.detach().clone(),
                             persistent=False)
        self.use_ref = False

    def forward(self, x):
        y = self.base(x)
        A, B = ((self.ref_A, self.ref_B) if self.use_ref
                else (self.lora_A, self.lora_B))
        d = F.linear(F.linear(x.float(), A), B) * self.scaling
        return y + d.to(y.dtype)

    def extra_repr(self):
        return (f"r={self.r}, alpha={self.alpha}, "
                f"in={self.base.in_features}, out={self.base.out_features}")


class LoRACarrier:

    name = "lora"
    TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


    MLA_TARGETS = ("q_b_proj", "kv_b_proj", "o_proj")

    @classmethod
    def _targets_for(cls, attn) -> tuple:
        for cand in (cls.TARGETS, cls.MLA_TARGETS):
            if all(isinstance(getattr(attn, t, None), nn.Linear) for t in cand):
                return cand
        raise RuntimeError(
            f"{type(attn).__name__}: neither {cls.TARGETS} nor {cls.MLA_TARGETS} "
            "are nn.Linear on this attention module — add the family's "
            "projection names to LoRACarrier")

    def __init__(self, flex, *, rank: int = 8, alpha: float = 0.0,
                 seed: int = 42, layers: list[int] | None = None,
                 targets: tuple | list | None = None):
        self.flex = flex
        idx = list(layers if layers is not None else flex.dims.full_attn_layers)
        assert idx, "LoRACarrier: no full-attention layers to wrap"
        self.layers = idx
        attn0 = getattr(flex.text_model.layers[idx[0]], "self_attn", None)
        assert attn0 is not None, f"layer {idx[0]} has no self_attn"
        self.targets = tuple(targets) if targets else self._targets_for(attn0)
        per_r = sum(getattr(flex.text_model.layers[li].self_attn, t).in_features
                    + getattr(flex.text_model.layers[li].self_attn, t).out_features
                    for li in idx for t in self.targets)
        if int(rank) < 0:
            tgt = theta_budget(flex)
            rank = max(1, round(tgt / per_r))
            print(f"[lora] targets={self.targets} on {len(idx)} layers; "
                  f"params = {per_r:,}/r; target {tgt:,}", flush=True)
            for R in (rank - 1, rank, rank + 1):
                if R < 1:
                    continue
                p = per_r * R
                print(f"[lora]   r={R:3d}  params={p:>12,}  dev="
                      f"{100 * (p - tgt) / tgt:+.3f}%"
                      + ("   <== chosen" if R == rank else ""), flush=True)
        self.rank = int(rank)
        self.alpha = float(alpha) if alpha else float(self.rank)
        g = torch.Generator().manual_seed(seed)
        self.mods: dict[str, LoRALinear] = {}
        for li in idx:
            layer = flex.text_model.layers[li]
            attn = getattr(layer, "self_attn", None)
            assert attn is not None, \
                f"layer {li} has no self_attn — not a full-attention layer"
            for t in self.targets:
                base = getattr(attn, t)
                mod = LoRALinear(base, self.rank, self.alpha, generator=g)
                setattr(attn, t, mod)
                self.mods[f"L{li}.{t}"] = mod
        print(f"[lora] wrapped {len(self.mods)} linears on layers {idx} "
              f"targets={self.targets} r={self.rank} alpha={self.alpha} "
              f"trainable={self.num_trainable():,}", flush=True)


    def trainable(self):
        return [p for m in self.mods.values() for p in (m.lora_A, m.lora_B)]

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable())

    def param_groups(self, lr: float):
        return [{"params": self.trainable(), "lr": lr}]

    def clip_grads_(self, max_norm: float) -> float:
        return clip_frobenius_(self.trainable(), max_norm)

    def _set_ref(self, flag: bool):
        for m in self.mods.values():
            m.use_ref = flag

    def generate(self, prompt_rows, *, eos_ids, pad_id, max_new_tokens,
                 temperature: float, chunk: int = 32):
        return generate_batch(self.flex, prompt_rows=prompt_rows,
                              eos_ids=eos_ids, pad_id=pad_id,
                              max_new_tokens=max_new_tokens,
                              temperature=temperature, chunk=chunk)

    def logprobs(self, prompts, responses, pad_id, *, grad,
                 want_entropy: bool = False, grad_checkpoint: bool = False,
                 ref: bool = False):
        if ref:
            self._set_ref(True)
        try:
            return plain_logprobs(self.flex, prompts, responses, pad_id,
                                  grad=grad and not ref,
                                  want_entropy=want_entropy,
                                  grad_checkpoint=grad_checkpoint)
        finally:
            if ref:
                self._set_ref(False)

    def stats(self) -> dict:
        with torch.no_grad():
            d2 = sum(float((m.scaling * (m.lora_B @ m.lora_A)).norm()) ** 2
                     for m in self.mods.values())
            dA = sum(float((m.lora_A - m.ref_A).norm()) ** 2
                     for m in self.mods.values())
            dB = sum(float((m.lora_B - m.ref_B).norm()) ** 2
                     for m in self.mods.values())
        return {"BAnorm": d2 ** 0.5,
                "dA_norm": dA ** 0.5, "dB_norm": dB ** 0.5}

    def save(self, out_dir, *, step: int, extra: dict | None = None):
        from safetensors.torch import save_file
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name, m in self.mods.items():
            tensors[f"{name}.A"] = m.lora_A.detach().float().cpu().contiguous()
            tensors[f"{name}.B"] = m.lora_B.detach().float().cpu().contiguous()
        save_file(tensors, str(p / "tensors.safetensors"))
        meta = dict(carrier=self.name, stage="ablation-rl", rl_step=step,
                    base_model=getattr(self.flex, "model_name", ""),
                    rank=self.rank, alpha=self.alpha, layers=self.layers,
                    targets=list(self.targets),
                    n_params=self.num_trainable(), **(extra or {}))
        (p / "meta.json").write_text(json.dumps(meta, indent=2,
                                                ensure_ascii=False))

    @classmethod
    def load(cls, path, flex):
        from safetensors.torch import load_file
        meta = json.loads((Path(path) / "meta.json").read_text())
        assert meta.get("carrier") == cls.name, meta.get("carrier")
        mn = getattr(flex, "model_name", "")
        if mn and meta.get("base_model"):
            assert meta["base_model"] == mn, (meta["base_model"], mn)
        c = cls(flex, rank=meta["rank"], alpha=meta["alpha"],
                layers=meta["layers"], targets=meta.get("targets"))
        tensors = load_file(str(Path(path) / "tensors.safetensors"))
        with torch.no_grad():
            for name, m in c.mods.items():
                m.lora_A.copy_(tensors[f"{name}.A"])
                m.lora_B.copy_(tensors[f"{name}.B"])

                m.ref_A.copy_(m.lora_A)
                m.ref_B.copy_(m.lora_B)
        return c

    def remove(self):
        for name, m in self.mods.items():
            li, t = name.split(".")
            layer = self.flex.text_model.layers[int(li[1:])]
            setattr(layer.self_attn, t, m.base)
        self.mods = {}


class _PrefixConcatKV:

    def __init__(self, k: torch.Tensor, v: torch.Tensor):
        self.k, self.v = k, v

    def update(self, key_states, value_states, layer_idx=None, *a, **kw):
        return (torch.cat([self.k, key_states], dim=2),
                torch.cat([self.v, value_states], dim=2))


class PrefixKVAttention(nn.Module):

    def __init__(self, base: nn.Module, k0: torch.Tensor, v0: torch.Tensor,
                 n_kv: int, head_dim: int):
        super().__init__()
        self.base = base
        self.n_kv, self.head_dim = int(n_kv), int(head_dim)
        self.n = int(k0.shape[0])
        assert k0.shape == v0.shape == (self.n, self.n_kv * self.head_dim), \
            (tuple(k0.shape), tuple(v0.shape), self.n, self.n_kv * self.head_dim)
        dev = next(base.parameters()).device
        self.k_p = nn.Parameter(k0.detach().to(device=dev, dtype=torch.float32))
        self.v_p = nn.Parameter(v0.detach().to(device=dev, dtype=torch.float32))
        self.register_buffer("ref_k", self.k_p.detach().clone(), persistent=False)
        self.register_buffer("ref_v", self.v_p.detach().clone(), persistent=False)
        self.use_ref = False

    def _prefix(self, batch: int, dtype) -> tuple[torch.Tensor, torch.Tensor]:
        K, V = ((self.ref_k, self.ref_v) if self.use_ref
                else (self.k_p, self.v_p))
        k = K.to(dtype).view(self.n, self.n_kv, self.head_dim).transpose(0, 1)
        v = V.to(dtype).view(self.n, self.n_kv, self.head_dim).transpose(0, 1)
        return (k.unsqueeze(0).expand(batch, -1, -1, -1),
                v.unsqueeze(0).expand(batch, -1, -1, -1))

    def forward(self, hidden_states, position_embeddings=None,
                attention_mask=None, past_key_values=None, **kwargs):
        if past_key_values is not None or self.n == 0:
            return self.base(hidden_states=hidden_states,
                             position_embeddings=position_embeddings,
                             attention_mask=attention_mask,
                             past_key_values=past_key_values, **kwargs)
        B, T = hidden_states.shape[:2]
        k, v = self._prefix(B, hidden_states.dtype)


        dt, dev = hidden_states.dtype, hidden_states.device
        q_pos = torch.arange(T, device=dev) + self.n
        k_pos = torch.cat([torch.arange(self.n, device=dev),
                           torch.arange(T, device=dev) + self.n])
        vis = k_pos[None, :] <= q_pos[:, None]
        w = getattr(self.base, "sliding_window", None)
        if w:
            vis = vis & (k_pos[None, :] > q_pos[:, None] - int(w))
        mask = torch.where(vis, torch.zeros((), dtype=dt, device=dev),
                           torch.full((), torch.finfo(dt).min, dtype=dt,
                                      device=dev))
        return self.base(hidden_states=hidden_states,
                         position_embeddings=position_embeddings,
                         attention_mask=mask[None, None],
                         past_key_values=_PrefixConcatKV(k, v), **kwargs)

    def extra_repr(self):
        return f"len={self.n}, n_kv={self.n_kv}, head_dim={self.head_dim}"


class PrefixKVCarrier:

    name = "prefixkv"

    def __init__(self, flex, *, plen: int = -1, init: str = "random",
                 init_std: float = 0.02, seed: int = 42,
                 seed_text_path: str = "", tensors: dict | None = None,
                 target_params: int = 0):
        self.flex = flex
        d = flex.dims
        self.layers = list(d.full_attn_layers)
        assert self.layers, "PrefixKVCarrier: no full-attention layers to prefix"
        try:
            n_kv, hd_k, hd_v = probe_kv_geometry(flex, self.layers[0])
            src = "probed"
        except Exception as e:
            n_kv, hd_k, hd_v = int(d.n_kv), int(d.head_dim), int(d.head_dim)
            src = f"config fallback ({type(e).__name__}: {e})"
        assert hd_k == hd_v, (
            f"{getattr(flex, 'model_name', '?')}: key head_dim {hd_k} != value "
            f"head_dim {hd_v} — a single (len, kv_dim) prefix cannot represent "
            "both; this carrier is structurally N/A on this backbone")
        self.n_kv, self.head_dim = int(n_kv), int(hd_k)
        self.kv_dim = self.n_kv * self.head_dim
        self.target_params = int(target_params) or theta_budget(flex)
        tcfg = getattr(flex, "text_cfg", None)
        lt = list(getattr(tcfg, "layer_types", None) or [])
        self.sliding_layers = [i for i in self.layers
                               if i < len(lt) and lt[i] == "sliding_attention"]
        per_len = 2 * len(self.layers) * self.kv_dim
        if plen < 0:
            plen = max(1, round(self.target_params / per_len))
        self.plen = int(plen)
        print(f"[prefixkv] kv_dim = n_kv({self.n_kv}) x head_dim({self.head_dim})"
              f" = {self.kv_dim} [{src}]; params = {len(self.layers)} layers x 2 "
              f"x len x {self.kv_dim} = {per_len:,}/len; target "
              f"{self.target_params:,} (KV-Skill on this backbone)", flush=True)
        for L in (self.plen - 1, self.plen, self.plen + 1):
            if L < 0:
                continue
            p = per_len * L
            print(f"[prefixkv]   len={L:4d}  params={p:>12,}  dev="
                  f"{100 * (p - self.target_params) / self.target_params:+.3f}%"
                  + ("   <== chosen" if L == self.plen else ""), flush=True)
        if self.sliding_layers:
            print(f"[prefixkv] {len(self.sliding_layers)}/{len(self.layers)} "
                  f"attached layers are sliding_attention (window="
                  f"{getattr(tcfg, 'sliding_window', None)}): the "
                  "prefix is only visible to queries inside that window — an "
                  "architectural reach limit of this carrier, applied "
                  "identically in rollout and learner", flush=True)
        self.init, self.init_std = init, float(init_std)
        self.seed_text_path = seed_text_path
        self.n_seed_tokens = 0
        self.mods: dict[int, PrefixKVAttention] = {}
        if self.plen == 0:
            print("[prefixkv] len=0 -> no wrap, bare base", flush=True)
            return
        if tensors is not None:
            init_kv = {li: (tensors[f"L{li}.K"].float(),
                            tensors[f"L{li}.V"].float())
                       for li in self.layers}
        elif init == "random":
            g = torch.Generator().manual_seed(seed)
            init_kv = {li: (torch.randn(self.plen, self.kv_dim, generator=g)
                            * self.init_std,
                            torch.randn(self.plen, self.kv_dim, generator=g)
                            * self.init_std)
                       for li in self.layers}
        elif init == "text":
            assert seed_text_path, "--prefix_init text needs the seed text path"
            init_kv = self._capture_text_kv(seed_text_path)
        else:
            raise ValueError(f"unknown prefixkv init {init!r} (random|text)")
        for li in self.layers:
            layer = flex.text_model.layers[li]
            attn = getattr(layer, "self_attn", None)
            assert attn is not None, \
                f"layer {li} has no self_attn — not a full-attention layer"
            mod = PrefixKVAttention(attn, init_kv[li][0], init_kv[li][1],
                                    self.n_kv, self.head_dim)
            layer.self_attn = mod
            self.mods[li] = mod
        print(f"[prefixkv] attached len={self.plen} init={init} to layers "
              f"{self.layers} ({len(self.layers)}/{d.n_layers}; the GDN "
              f"linear-attention layers have no KV cache -> no prefix there) "
              f"trainable={self.num_trainable():,}", flush=True)

    def _capture_text_kv(self, path: str) -> dict:
        from transformers import DynamicCache
        text = open(path).read()
        ids = self.flex.tokenizer(text, return_tensors="pt").input_ids[0]
        assert ids.numel() > 0, f"empty seed text {path}"
        cache = DynamicCache(config=self.flex.model.config)
        with torch.no_grad():
            self.flex.model(input_ids=ids.unsqueeze(0).to(self.flex.device),
                            past_key_values=cache, use_cache=True)
        self.n_seed_tokens = int(ids.numel())
        out = {}
        for li in self.layers:
            lay = cache.layers[li]
            k = lay.keys[0].transpose(0, 1).reshape(self.n_seed_tokens,
                                                    self.kv_dim)
            v = lay.values[0].transpose(0, 1).reshape(self.n_seed_tokens,
                                                      self.kv_dim)
            if self.n_seed_tokens >= self.plen:
                k, v = k[: self.plen], v[: self.plen]
            else:
                reps = math.ceil(self.plen / self.n_seed_tokens)
                k = k.repeat(reps, 1)[: self.plen]
                v = v.repeat(reps, 1)[: self.plen]
            out[li] = (k.float().cpu(), v.float().cpu())
        return out


    def trainable(self):
        return [p for m in self.mods.values() for p in (m.k_p, m.v_p)]

    def num_trainable(self) -> int:
        return sum(p.numel() for p in self.trainable())

    def param_groups(self, lr: float):
        return [{"params": self.trainable(), "lr": lr}]

    def clip_grads_(self, max_norm: float) -> float:
        return clip_frobenius_(self.trainable(), max_norm)

    def _set_ref(self, flag: bool):
        for m in self.mods.values():
            m.use_ref = flag

    @torch.no_grad()
    def generate(self, prompt_rows, *, eos_ids, pad_id, max_new_tokens,
                 temperature: float, chunk: int = 32):
        if self.plen == 0:
            return generate_batch(self.flex, prompt_rows=prompt_rows,
                                  eos_ids=eos_ids, pad_id=pad_id,
                                  max_new_tokens=max_new_tokens,
                                  temperature=temperature, chunk=chunk)
        from transformers import DynamicCache
        flex, n = self.flex, self.plen
        outs: list[list[int]] = []
        eos_sorted = sorted(eos_ids)
        for i in range(0, len(prompt_rows), chunk):
            rows = prompt_rows[i:i + chunk]
            m, L = len(rows), max(len(r) for r in rows)
            input_ids = torch.full((m, L), pad_id, dtype=torch.long)
            mask = torch.zeros(m, n + L, dtype=torch.long)
            mask[:, :n] = 1
            for j, r in enumerate(rows):
                input_ids[j, L - len(r):] = torch.tensor(r, dtype=torch.long)
                mask[j, n + L - len(r):] = 1
            cache = DynamicCache(config=flex.model.config)
            for li, mod in self.mods.items():
                k, v = mod._prefix(m, flex.dtype)
                cache.update(k, v, li)
            gen = flex.model.generate(
                input_ids=input_ids.to(flex.device),
                attention_mask=mask.to(flex.device), past_key_values=cache,
                do_sample=temperature > 0, temperature=max(temperature, 1e-6),
                top_p=1.0, top_k=0, max_new_tokens=max_new_tokens,
                pad_token_id=pad_id, eos_token_id=eos_sorted)
            for j in range(m):
                resp = gen[j, L:].tolist()
                for k2, t in enumerate(resp):
                    if t in eos_ids:
                        resp = resp[:k2]
                        break
                else:
                    while resp and resp[-1] == pad_id:
                        resp.pop()
                outs.append(resp)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return outs

    def logprobs(self, prompts, responses, pad_id, *, grad,
                 want_entropy: bool = False, grad_checkpoint: bool = False,
                 ref: bool = False):
        if self.plen == 0:
            return plain_logprobs(self.flex, prompts, responses, pad_id,
                                  grad=grad, want_entropy=want_entropy,
                                  grad_checkpoint=grad_checkpoint)
        flex = self.flex
        input_ids, rows, cols, targets = _pad_batch(prompts, responses, pad_id,
                                                    flex.device)
        B, T = input_ids.shape
        pos = (torch.arange(T, device=flex.device, dtype=torch.long)
               + self.plen).unsqueeze(0).expand(B, -1)
        use_grad = grad and not ref
        ctx = torch.enable_grad() if use_grad else torch.no_grad()
        ckpt = use_grad and grad_checkpoint
        if ref:
            self._set_ref(True)
        if ckpt:
            flex.text_model.train()
        try:
            with ctx:
                hidden = flex.text_model(input_ids=input_ids, position_ids=pos,
                                         use_cache=False).last_hidden_state
                return _logprobs_from_hidden(hidden, rows, cols, targets,
                                             flex.lm_head,
                                             want_entropy=want_entropy)
        finally:
            if ckpt:
                flex.text_model.eval()
            if ref:
                self._set_ref(False)

    def stats(self) -> dict:
        with torch.no_grad():
            kn = sum(float(m.k_p.norm()) ** 2 for m in self.mods.values())
            vn = sum(float(m.v_p.norm()) ** 2 for m in self.mods.values())
            dk = sum(float((m.k_p - m.ref_k).norm()) ** 2
                     for m in self.mods.values())
            dv = sum(float((m.v_p - m.ref_v).norm()) ** 2
                     for m in self.mods.values())
        return {"PKnorm": kn ** 0.5, "PVnorm": vn ** 0.5,
                "dK_norm": dk ** 0.5, "dV_norm": dv ** 0.5}

    def save(self, out_dir, *, step: int, extra: dict | None = None):
        from safetensors.torch import save_file
        p = Path(out_dir)
        p.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for li, m in self.mods.items():
            tensors[f"L{li}.K"] = m.k_p.detach().float().cpu().contiguous()
            tensors[f"L{li}.V"] = m.v_p.detach().float().cpu().contiguous()
        save_file(tensors, str(p / "tensors.safetensors"))
        meta = dict(
            carrier=self.name, stage="ablation-rl", rl_step=step,
            base_model=getattr(self.flex, "model_name", ""),
            plen=self.plen, kv_dim=self.kv_dim, n_kv=self.n_kv,
            head_dim=self.head_dim, attach_layers=self.layers,
            sliding_layers=self.sliding_layers,
            target_params=self.target_params,
            n_layers_total=self.flex.dims.n_layers,
            prefix_init=self.init, init_std=self.init_std,
            seed_text=self.seed_text_path, n_seed_tokens=self.n_seed_tokens,
            n_params=self.num_trainable(),
            position_mode="prefix-first",
            hybrid_note=(
                "KV prefix attaches ONLY to the layers that HAVE a KV cache "
                f"({len(self.layers)}/{self.flex.dims.n_layers} here); on a "
                "GDN/Mamba hybrid the linear-attention layers have no KV cache "
                "to prefix — design fact of the architecture, not a defect. "
                "Their recurrent state stays native (prefix invisible to "
                "them, consistently in rollout AND learner). On a "
                "sliding-window backbone the attached sliding layers see the "
                "prefix only inside their window (see sliding_layers)."),
            impl_route=(
                "generate: pre-filled hybrid DynamicCache passed as "
                "past_key_values + attention_mask widened by plen (native HF "
                "resume-from-cache path); learner logprobs: per-attention "
                "forward wrapper concatenating prefix K/V through a stateless "
                "one-shot cache + explicit prefix+causal 4D mask + "
                "position_ids offset (survives gradient checkpointing, which "
                "strips past_key_values at GradientCheckpointingLayer)"),
            identity_note=(
                "a KV prefix cannot be exactly identity at init — once it "
                "exists it is attended (same caveat as softprefix); init="
                "random small-std or init=text (real KV of the seed text, the "
                "standard prefix-tuning warm start)"),
            **(extra or {}))
        (p / "meta.json").write_text(json.dumps(meta, indent=2,
                                                ensure_ascii=False))

    @classmethod
    def load(cls, path, flex):
        from safetensors.torch import load_file
        meta = json.loads((Path(path) / "meta.json").read_text())
        assert meta.get("carrier") == cls.name, meta.get("carrier")
        mn = getattr(flex, "model_name", "")
        if mn and meta.get("base_model"):
            assert meta["base_model"] == mn, (meta["base_model"], mn)
        assert list(meta["attach_layers"]) == list(flex.dims.full_attn_layers), \
            (meta["attach_layers"], flex.dims.full_attn_layers)
        t = load_file(str(Path(path) / "tensors.safetensors"))

        return cls(flex, plen=meta["plen"],
                   init=meta.get("prefix_init", "random"),
                   init_std=meta.get("init_std", 0.02),
                   seed_text_path=meta.get("seed_text", ""), tensors=t)

    def remove(self):
        for li, m in self.mods.items():
            self.flex.text_model.layers[li].self_attn = m.base
        self.mods = {}


def load_carrier(path, flex):
    meta = json.loads((Path(path) / "meta.json").read_text())
    if meta.get("is_kvskill"):
        return SkillCarrier.load(path, flex)
    kind = meta.get("carrier")
    if kind == SoftPrefixCarrier.name:
        return SoftPrefixCarrier.load(path, flex)
    if kind == LoRACarrier.name:
        return LoRACarrier.load(path, flex)
    if kind == PrefixKVCarrier.name:
        return PrefixKVCarrier.load(path, flex)
    raise ValueError(f"{path}: meta.json has neither is_kvskill=True nor a "
                     f"known carrier field (got {kind!r})")
