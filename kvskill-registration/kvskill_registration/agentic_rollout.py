"""Skill-injected multi-turn agentic rollout harness."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Protocol

import torch


class AgenticEnv(Protocol):
    def reset(self) -> dict: ...
    def step(self, action: str) -> dict: ...
    @property
    def task_prompt(self) -> str: ...
    @property
    def system_prompt(self) -> str: ...


@dataclass
class RolloutResult:
    success: float
    turns: int
    transcript: list = field(default_factory=list)


ACTION_RE = re.compile(r"(?:action|Action|ACTION)\s*[:>]\s*(.+)")


def parse_action(text: str, admissible: list | None) -> str:
    m = ACTION_RE.search(text)
    cand = m.group(1).strip() if m else next((l.strip() for l in reversed(text.splitlines()) if l.strip()), text.strip())
    cand = cand.strip().strip('"').strip("`").rstrip(".")
    if admissible:
        low = cand.lower()
        for a in admissible:
            if a.lower() == low:
                return a
        for a in admissible:
            if a.lower() in low or low in a.lower():
                return a
    return cand


@torch.no_grad()
def run_rollout(model, tok, injector, skill, env: AgenticEnv, *, skill_text: str | None = None,
                max_turns: int = 20, max_new: int = 64, hist_chars: int = 3000) -> RolloutResult:
    injector.skill = skill
    sys_p = env.system_prompt
    if skill_text is not None:
        sys_p = f"{sys_p}\n\n## Loaded Skill\n{skill_text.strip()}"
    obs = env.reset()
    history = []
    transcript = []
    total_r = 0.0
    for turn in range(max_turns):
        adm = obs.get("admissible")
        adm_str = ("\nAvailable actions:\n" + "\n".join(f"- {a}" for a in adm)) if adm else ""
        user = (f"{env.task_prompt}\n\nObservation:\n{obs['observation']}{adm_str}\n\n"
                f"Respond with a single line: Action: <your action>")
        msgs = [{"role": "system", "content": sys_p}]
        for role, content in history[-6:]:
            msgs.append({"role": role, "content": content[:hist_chars]})
        msgs.append({"role": "user", "content": user[:hist_chars * 2]})
        x = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                    enable_thinking=False, return_tensors="pt")
        ids = (x if isinstance(x, torch.Tensor) else x["input_ids"])
        ids = (ids if ids.dim() == 2 else ids.unsqueeze(0)).to("cuda")
        out = model.generate(input_ids=ids, max_new_tokens=max_new, do_sample=False)
        gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        action = parse_action(gen, adm)
        history.append(("user", user))
        history.append(("assistant", f"Action: {action}"))
        step = env.step(action)
        total_r += step.get("reward", 0.0)
        transcript.append({"turn": turn, "action": action, "obs": obs["observation"][:200]})
        obs = {"observation": step["observation"], "admissible": step.get("admissible")}
        if step.get("done"):
            injector.skill = None
            return RolloutResult(success=float(step.get("reward", 0.0) > 0 or total_r > 0),
                                 turns=turn + 1, transcript=transcript)
    injector.skill = None
    return RolloutResult(success=float(total_r > 0), turns=max_turns, transcript=transcript)
