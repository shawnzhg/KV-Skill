"""SearchQA verifier reward — a thin wrapper over skillopt's own evaluator:."""

from __future__ import annotations


def reward(prediction_text: str, item: dict, *, aux_w: float = 0.0) -> float:
    from skillopt.envs.searchqa.evaluator import evaluate

    result = evaluate(prediction_text, item["answers"])
    em = float(result["em"])
    if aux_w <= 0.0:
        return em
    return em + aux_w * float(result["f1"]) * (1.0 - em)
