"""Multimodal (image) prompt handling for the KV-Skill branch."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


def config_is_multimodal(cfg) -> bool:
    return getattr(cfg, "vision_config", None) is not None and (
        getattr(cfg, "image_token_id", None) is not None
        or getattr(cfg, "image_token_index", None) is not None)


@dataclass
class MMPrompt:

    ids: list[int]
    text: str
    images: list[str]
    extra: dict = field(default_factory=dict)


    tensors: bool = True

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)


def build_mm_prompt(flex, messages: list[dict], *, max_tokens: int | None = None,
                    enable_thinking: bool = False, tensors: bool = True) -> MMPrompt:
    from kvskill.chat import PromptTooLongError

    proc = flex.processor
    kw = dict(add_generation_prompt=True)
    try:
        text = proc.apply_chat_template(messages, tokenize=False,
                                        enable_thinking=enable_thinking, **kw)
    except TypeError:
        text = proc.apply_chat_template(messages, tokenize=False, **kw)
    images = [c["image"] for m in messages if isinstance(m.get("content"), list)
              for c in m["content"] if c.get("type") == "image"]
    if not tensors:
        ids = proc.tokenizer(text, add_special_tokens=False)["input_ids"]
        return MMPrompt(ids=ids, text=text, images=images, extra={}, tensors=False)
    try:
        out = proc.apply_chat_template(messages, tokenize=True, return_dict=True,
                                       return_tensors="pt",
                                       enable_thinking=enable_thinking, **kw)
    except TypeError:
        out = proc.apply_chat_template(messages, tokenize=True, return_dict=True,
                                       return_tensors="pt", **kw)
    ids = out["input_ids"][0].tolist()
    if max_tokens is not None and len(ids) > max_tokens:
        raise PromptTooLongError(
            f"prompt has {len(ids)} tokens > cap {max_tokens} "
            f"(image expansion included)")
    extra = {k: v for k, v in out.items()
             if k not in ("input_ids", "attention_mask")}
    return MMPrompt(ids=ids, text=text, images=images, extra=extra)


_POSITIONAL_SUFFIXES = ("token_type_ids",)


def _is_positional(key: str, t) -> bool:
    if not key.endswith(_POSITIONAL_SUFFIXES):
        return False
    assert torch.is_tensor(t) and t.dim() >= 2 and t.shape[0] == 1, (
        f"{key} is treated as per-position but has shape "
        f"{tuple(t.shape) if torch.is_tensor(t) else type(t)}")
    return True


def _assert_unambiguous(key: str, vals, lens) -> None:
    if all(torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == 1
           and v.shape[1] == n for v, n in zip(vals, lens)):
        raise RuntimeError(
            f"processor key {key!r} has a (1, prompt_len) shape in every prompt, "
            "so it cannot be told apart from a per-position tensor; add it to "
            "kvskill.mm._POSITIONAL_SUFFIXES if that is what it is")


def _ship(t, device, dtype):
    if dtype is not None and torch.is_tensor(t) and t.is_floating_point():
        return t.to(device=device, dtype=dtype)
    return t.to(device)


def stack_mm(prompts: list[MMPrompt], width: int, device, dtype=None) -> dict:
    if not prompts:
        return {}
    keys = list(prompts[0].extra)
    for p in prompts:
        assert p.tensors, \
            "MMPrompt built with tensors=False reached a learner forward"
        assert list(p.extra) == keys, \
            f"processor emitted different keys for two prompts: {keys} vs {list(p.extra)}"
    lens = [len(p) for p in prompts]
    out: dict = {}
    for k in keys:
        vals = [p.extra[k] for p in prompts]
        if _is_positional(k, vals[0]):
            rows = []
            for n, v in zip(lens, vals):
                assert v.shape[1] == n, (k, v.shape, n)
                row = torch.zeros(1, width, *v.shape[2:], dtype=v.dtype)
                row[:, :n] = v
                rows.append(row)
            out[k] = _ship(torch.cat(rows, dim=0), device, dtype)
        else:
            _assert_unambiguous(k, vals, lens)
            out[k] = _ship(torch.cat(list(vals), dim=0), device, dtype)
    return out


def mm_forward(flex, input_ids, mm_kwargs: dict, *, attention_mask=None):
    out = flex.mm_model(input_ids=input_ids, attention_mask=attention_mask,
                        use_cache=False, **mm_kwargs)
    h = getattr(out, "last_hidden_state", None)
    if h is None:
        raise TypeError(
            f"{type(flex.mm_model).__name__} returned {type(out).__name__} "
            "without last_hidden_state")
    return h


@torch.no_grad()
def generate_mm(flex, prompts: list[MMPrompt], *, eos_ids, pad_id, max_new_tokens,
                temperature: float, chunk: int = 1) -> list[list[int]]:
    outs: list[list[int]] = []
    eos_sorted = sorted(eos_ids)
    assert all(p.tensors for p in prompts), \
        "generate_mm needs processed prompts (build_mm_prompt(..., tensors=True))"
    for i in range(0, len(prompts), chunk):
        rows = prompts[i:i + chunk]
        L = max(len(r) for r in rows)
        input_ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
        mask = torch.zeros(len(rows), L, dtype=torch.long)
        for j, r in enumerate(rows):
            input_ids[j, L - len(r):] = torch.tensor(r.ids, dtype=torch.long)
            mask[j, L - len(r):] = 1
        mm = {}
        lens = [len(r) for r in rows]
        for k in list(rows[0].extra):
            vals = [r.extra[k] for r in rows]
            if _is_positional(k, vals[0]):
                padded = []
                for n, v in zip(lens, vals):
                    row = torch.zeros(1, L, *v.shape[2:], dtype=v.dtype)
                    row[:, L - n:] = v
                    padded.append(row)
                mm[k] = _ship(torch.cat(padded, dim=0), flex.device, flex.dtype)
            else:
                _assert_unambiguous(k, vals, lens)
                mm[k] = _ship(torch.cat(vals, dim=0), flex.device, flex.dtype)
        gen = flex.model.generate(
            input_ids=input_ids.to(flex.device), attention_mask=mask.to(flex.device),
            do_sample=temperature > 0, temperature=max(temperature, 1e-6),
            top_p=1.0, top_k=0, max_new_tokens=max_new_tokens,
            pad_token_id=pad_id, eos_token_id=eos_sorted, **mm)
        for j in range(len(rows)):
            resp = gen[j, L:].tolist()
            for k, t in enumerate(resp):
                if t in eos_ids:
                    resp = resp[:k]
                    break
            else:
                while resp and resp[-1] == pad_id:
                    resp.pop()
            outs.append(resp)
        torch.cuda.empty_cache()
    return outs
