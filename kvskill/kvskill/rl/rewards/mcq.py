"""MCQ verifier reward for CommonsenseQA / OpenBookQA / ARC-Challenge:."""

from __future__ import annotations


def reward(prediction_text: str, item: dict) -> float:
    from skillopt.envs.livemathematicianbench.evaluator import evaluate

    result = evaluate(
        prediction_text,
        correct_choice=item["correct_choice"],
        choices=item["choices"],
    )
    return float(result["em"])
