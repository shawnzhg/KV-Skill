"""Multimodal (DocVQA) bridge for the ablation carriers."""

from __future__ import annotations

from contextlib import contextmanager

import torch

from kvskill.hf.batching import _logprobs_from_hidden, _pad_batch

from kvskill.mm import (
    _assert_unambiguous,
    _is_positional,
    _ship,
    build_mm_prompt,
    stack_mm,
)


DOCVQA_FACE = {
    "enable_thinking": False,
    "train_max_new": 512,
    "val_max_new": 2048,
    "test_max_new": 2048,
    "max_prompt_tokens": 20480,
    "beta_kl": 0.03,
    "eval_chunk": 1,
    "train_chunk": 8,
}


def build_prompt(flex, task, item, *, max_tokens: int | None = None):
    return build_mm_prompt(flex, task.build_messages(item),
                           max_tokens=max_tokens,
                           enable_thinking=DOCVQA_FACE["enable_thinking"],
                           tensors=True)


@contextmanager
def _patched_forward(module, fn):
    had = "forward" in module.__dict__
    old = module.__dict__.get("forward")
    module.forward = fn
    try:
        yield
    finally:
        if had:
            module.forward = old
        else:
            del module.__dict__["forward"]


def merged_stream(flex, input_ids, mm_kwargs: dict, *, attention_mask=None) -> dict:
    cap: dict = {}

    def spy(*args, **kw):
        assert not args, (f"{type(flex.mm_model).__name__} called the text stack "
                          "positionally — mm_bridge.merged_stream needs kwargs")
        cap.update(kw)
        from transformers.modeling_outputs import BaseModelOutputWithPast
        return BaseModelOutputWithPast(last_hidden_state=kw["inputs_embeds"])

    with _patched_forward(flex.text_model, spy), torch.no_grad():
        flex.mm_model(input_ids=input_ids, attention_mask=attention_mask,
                      use_cache=False, **mm_kwargs)
    assert cap, (f"{type(flex.mm_model).__name__} never called the text stack — "
                 "mm_bridge cannot see the merged stream")
    assert cap.get("inputs_embeds") is not None, \
        "the multimodal wrapper passed no inputs_embeds"
    assert cap.get("position_ids") is not None, (
        "the multimodal wrapper could not build position ids (it returned None) "
        "— the prompt is missing the processor's mm_token_type_ids / grids")
    cap.pop("past_key_values", None)
    cap["input_ids"] = None
    cap["use_cache"] = False
    return cap


def _positions(pos, *, n_pre: int, offset: int):
    if not n_pre and not offset:
        return pos
    p = pos + offset
    if n_pre:
        head = torch.arange(n_pre, device=p.device, dtype=p.dtype)
        head = head.expand(*p.shape[:-1], n_pre)
        p = torch.cat([head, p], dim=-1)
    return p


def _prefix_spec(carrier, ref: bool):
    name = getattr(carrier, "name", "")
    if name == "softprefix":
        return (carrier.P0 if ref else carrier.P), int(carrier.n_tokens)
    if name == "prefixkv":
        return None, int(getattr(carrier, "plen", 0))
    if name in ("KV-Skill", "lora"):
        return None, 0
    raise ValueError(f"mm_bridge does not know carrier {name!r}")


@contextmanager
def _armed(carrier, ref: bool):
    name = getattr(carrier, "name", "")
    if name == "KV-Skill":
        carrier.branch.bind(carrier.ref if ref else carrier.theta)
        try:
            yield
        finally:
            carrier.branch.bind(carrier.theta)
        return
    if name in ("lora", "prefixkv") and ref:
        carrier._set_ref(True)
        try:
            yield
        finally:
            carrier._set_ref(False)
        return
    yield


def logprobs(flex, carrier, prompts, responses, pad_id, *, grad: bool,
             want_entropy: bool = False, grad_checkpoint: bool = False,
             ref: bool = False):
    input_ids, rows, cols, targets = _pad_batch(prompts, responses, pad_id,
                                                flex.device)
    mm = stack_mm(list(prompts), input_ids.shape[1], flex.device, flex.dtype)
    pre, off = _prefix_spec(carrier, ref)
    n_pre = 0 if pre is None else int(pre.shape[0])
    use_grad = grad and not ref
    ckpt = use_grad and grad_checkpoint

    with _armed(carrier, ref):


        kw = merged_stream(flex, input_ids, mm)
        if pre is not None:
            p = pre.to(flex.dtype).unsqueeze(0).expand(input_ids.shape[0], -1, -1)
            if not use_grad:
                p = p.detach()
            kw["inputs_embeds"] = torch.cat([p, kw["inputs_embeds"]], dim=1)
        kw["position_ids"] = _positions(kw["position_ids"], n_pre=n_pre,
                                        offset=off)
        ctx = torch.enable_grad() if use_grad else torch.no_grad()
        if ckpt:

            flex.text_model.train()
        try:
            with ctx:
                hidden = flex.text_model(**kw).last_hidden_state
                return _logprobs_from_hidden(hidden, rows, cols + n_pre, targets,
                                             flex.lm_head,
                                             want_entropy=want_entropy)
        finally:
            if ckpt:
                flex.text_model.eval()


def _left_pad_mm(flex, rows, pad_id):
    L = max(len(r) for r in rows)
    input_ids = torch.full((len(rows), L), pad_id, dtype=torch.long)
    mask = torch.zeros(len(rows), L, dtype=torch.long)
    for j, r in enumerate(rows):
        input_ids[j, L - len(r):] = torch.tensor(r.ids, dtype=torch.long)
        mask[j, L - len(r):] = 1
    lens = [len(r) for r in rows]
    mm: dict = {}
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
            mm[k] = _ship(torch.cat(list(vals), dim=0), flex.device, flex.dtype)
    return input_ids.to(flex.device), mask.to(flex.device), mm


def _sample(logits, temperature: float):
    if temperature <= 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)


@torch.no_grad()
def generate(flex, carrier, prompts, *, eos_ids, pad_id, max_new_tokens,
             temperature: float, chunk: int = 1) -> list[list[int]]:
    from transformers import DynamicCache

    pre, off = _prefix_spec(carrier, ref=False)
    n_pre = 0 if pre is None else int(pre.shape[0])
    plen = int(getattr(carrier, "plen", 0)) if carrier.name == "prefixkv" else 0
    eos_t = torch.tensor(sorted(eos_ids), device=flex.device, dtype=torch.long)
    outs: list[list[int]] = []

    for i in range(0, len(prompts), chunk):
        rows = [p() if callable(p) else p for p in prompts[i:i + chunk]]
        assert all(r.tensors for r in rows), \
            "mm_bridge.generate needs processed prompts (tensors=True)"
        input_ids, mask, mm = _left_pad_mm(flex, rows, pad_id)
        B = input_ids.shape[0]

        with _armed(carrier, False):
            kw = merged_stream(flex, input_ids, mm, attention_mask=mask)
            emb = kw["inputs_embeds"]
            if pre is not None:
                emb = torch.cat([pre.detach().to(flex.dtype).unsqueeze(0)
                                 .expand(B, -1, -1), emb], dim=1)
            pos = _positions(kw["position_ids"], n_pre=n_pre, offset=off)
            cache = DynamicCache(config=flex.text_model.config)
            if plen:
                for li, mod in carrier.mods.items():
                    k, v = mod._prefix(B, flex.dtype)
                    cache.update(k, v, li)
            n_extra = n_pre + plen
            am = mask
            if n_extra:
                am = torch.cat([torch.ones(B, n_extra, dtype=mask.dtype,
                                           device=mask.device), mask], dim=1)
            h = flex.text_model(inputs_embeds=emb, position_ids=pos,
                                attention_mask=am, past_key_values=cache,
                                use_cache=True).last_hidden_state[:, -1]

            nxt = pos[..., -1]
            while nxt.dim() > 1:
                nxt = nxt.max(dim=0).values
            nxt = nxt + 1
            cur = _sample(flex.lm_head(h).float(), temperature)

            done = torch.zeros(B, dtype=torch.bool, device=flex.device)
            steps: list[torch.Tensor] = []
            for t in range(max_new_tokens):
                tok = torch.where(done, torch.full_like(cur, pad_id), cur)
                steps.append(tok)
                done = done | (tok.unsqueeze(-1) == eos_t).any(dim=-1)
                if bool(done.all()) or t == max_new_tokens - 1:
                    break
                e = flex.text_model.embed_tokens(tok).unsqueeze(1)
                step_pos = (nxt + t).view(1, B, 1).expand(*pos.shape[:-1], 1) \
                    if pos.dim() == 3 else (nxt + t).view(B, 1)
                am = torch.cat([am, torch.ones(B, 1, dtype=am.dtype,
                                               device=am.device)], dim=1)
                h = flex.text_model(inputs_embeds=e, position_ids=step_pos,
                                    attention_mask=am, past_key_values=cache,
                                    use_cache=True).last_hidden_state[:, -1]
                cur = _sample(flex.lm_head(h).float(), temperature)

        grid = torch.stack(steps, dim=1).tolist() if steps else [[] for _ in range(B)]
        for j in range(B):
            resp = grid[j]
            for k, t in enumerate(resp):
                if t in eos_ids:
                    resp = resp[:k]
                    break
            else:
                while resp and resp[-1] == pad_id:
                    resp.pop()
            outs.append(resp)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return outs


class MMCarrier:

    def __init__(self, flex, carrier, *, chunk: int | None = None,
                 eval_chunk: int | None = None):
        self.flex = flex
        self.carrier = carrier
        self.chunk = int(chunk or DOCVQA_FACE["train_chunk"])
        self.eval_chunk = int(eval_chunk or DOCVQA_FACE["eval_chunk"])

    @property
    def name(self):
        return self.carrier.name

    def __getattr__(self, k):
        return getattr(self.__dict__["carrier"], k)

    def generate(self, prompts, *, eos_ids, pad_id, max_new_tokens,
                 temperature: float, chunk: int = 0):
        c = self.eval_chunk if temperature <= 0 else self.chunk
        return generate(self.flex, self.carrier, prompts, eos_ids=eos_ids,
                        pad_id=pad_id, max_new_tokens=max_new_tokens,
                        temperature=temperature, chunk=c)

    def logprobs(self, prompts, responses, pad_id, *, grad,
                 want_entropy: bool = False, grad_checkpoint: bool = False,
                 ref: bool = False):
        return logprobs(self.flex, self.carrier, prompts, responses, pad_id,
                        grad=grad, want_entropy=want_entropy,
                        grad_checkpoint=grad_checkpoint, ref=ref)
