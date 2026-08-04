"""AlfWorldEnv: text-only AlfredTWEnv wrapped to the AgenticEnv protocol."""
from __future__ import annotations
import os
import re
from pathlib import Path

import yaml

_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S | re.I)

ALFWORLD_SYSTEM = (
    "You are an embodied agent solving a household task in a text environment. Each turn you receive "
    "the current observation and the list of admissible actions. Choose ONE admissible action that "
    "makes progress toward the goal. Respond in the format <think>reasoning</think><action>your "
    "chosen action</action>."
)


_ROOT = os.path.join(os.environ.get(
    "KVSKILL_REGISTRATION_ROOT", str(Path(__file__).resolve().parent.parent)), "..")
_VENDOR_CFG = (f"{_ROOT}/SoftSkill/"
               "skillopt/envs/alfworld/vendor/config_tw.yaml")


def _load_cfg():
    with open(_VENDOR_CFG) as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("general", {})["use_cuda"] = False
    return cfg


class AlfWorldEnv:

    def __init__(self, gamefile: str, max_steps: int = 40):
        from alfworld.agents.environment import get_environment
        cfg = _load_cfg()
        EnvCls = get_environment(cfg["env"]["type"])
        gf = gamefile

        class _Single(EnvCls):
            def collect_game_files(self, verbose=False):
                self.game_files = [gf]
                self.num_games = 1

        self._env = _Single(cfg, train_eval="eval_out_of_distribution")
        self._tw = self._env.init_env(batch_size=1)
        self.max_steps = max_steps
        self._task = ""
        self._won = False

    @property
    def system_prompt(self) -> str:
        return ALFWORLD_SYSTEM

    @property
    def task_prompt(self) -> str:
        return f"Your task: {self._task}" if self._task else "Complete the household task."

    def _extract_task(self, obs_text: str) -> str:

        m = re.search(r"[Yy]our task is to:\s*(.+)", obs_text)
        return m.group(1).strip() if m else ""

    def reset(self) -> dict:
        obs, infos = self._tw.reset()
        text = obs[0] if isinstance(obs, (list, tuple)) else obs
        self._task = self._extract_task(text)
        adm = infos.get("admissible_commands", [[None]])[0]
        return {"observation": text, "admissible": adm}

    def step(self, action: str) -> dict:
        obs, scores, dones, infos = self._tw.step([action])
        text = obs[0] if isinstance(obs, (list, tuple)) else obs
        won = bool(infos.get("won", [False])[0])
        done = bool(dones[0]) or won
        self._won = won
        adm = infos.get("admissible_commands", [[None]])[0]
        return {"observation": text, "admissible": adm, "done": done,
                "reward": 1.0 if won else 0.0}


def resolve_alfworld_env(default="data/alfworld_data"):
    os.environ.setdefault("ALFWORLD_DATA", default)
    return os.environ["ALFWORLD_DATA"]


def list_games(split_dir: str, split: str, alfworld_data: str, limit: int | None = None) -> list[dict]:
    import json
    items = json.load(open(os.path.join(split_dir, split, "items.json")))
    out = []
    for it in items:
        gf = it["gamefile"]
        if not os.path.isabs(gf):
            gf = os.path.join(alfworld_data, gf)
        if not gf.endswith(".tw-pddl"):

            cand = os.path.join(gf, "game.tw-pddl")
            gf = cand if os.path.exists(cand) else gf
        if os.path.exists(gf):
            out.append({"id": it.get("id"), "gamefile": gf, "task_type": it.get("task_type")})
    return out[:limit] if limit else out
