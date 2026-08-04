"""DocVQA verifier reward — a thin wrapper over SkillOpt's own ANLS evaluator."""

from __future__ import annotations


def _anls(prediction_text: str, item: dict) -> float:
    from skillopt.envs.docvqa.evaluator import evaluate

    return float(evaluate(prediction_text, item.get("answers", []))["anls"])


def reward(prediction_text: str, item: dict) -> float:
    return _anls(prediction_text, item)


def hard_reward(prediction_text: str, item: dict) -> float:
    return float(_anls(prediction_text, item) >= 0.999)
