"""Task adapters: the trainer only sees this tiny interface."""

from __future__ import annotations


class LiveMathTask:
    name = "livemath"

    def __init__(self):
        from kvskill.data import livemath

        self._mod = livemath
        self.train_items = livemath.load_split("train")
        self.val_items = livemath.load_split("val")
        self.test_items = livemath.load_split("test")

    def build_messages(self, item: dict) -> list[dict]:
        return self._mod.build_messages(item, skill_content="")

    def reward(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.livemath import reward

        return reward(text, item)

    def metric(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.livemath import reward

        return reward(text, item)


class SearchQATask:
    name = "searchqa"

    def __init__(self, reward_aux_w: float = 0.0):
        from kvskill.data import searchqa


        self.reward_aux_w = float(reward_aux_w)
        self._mod = searchqa
        self.train_items = searchqa.load_split("train")
        self.val_items = searchqa.load_split("val")
        self.test_items = searchqa.load_split("test")

    def build_messages(self, item: dict) -> list[dict]:
        return self._mod.build_messages(item, skill_content="")

    def reward(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.searchqa import reward

        return reward(text, item, aux_w=self.reward_aux_w)

    def metric(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.searchqa import reward

        return reward(text, item, aux_w=0.0)


class McqTask:

    name = ""

    def __init__(self):
        from kvskill.data import mcq

        self._mod = mcq.get(self.name)
        self.train_items = self._mod.load_split("train")
        self.val_items = self._mod.load_split("val")
        self.test_items = self._mod.load_split("test")

    def build_messages(self, item: dict) -> list[dict]:
        return self._mod.build_messages(item, skill_content="")

    def reward(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.mcq import reward

        return reward(text, item)

    def metric(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.mcq import reward

        return reward(text, item)


class DocVQATask:

    name = "docvqa"
    is_multimodal = True
    cut_first_answer = False

    def __init__(self):
        from kvskill.data import docvqa

        self._mod = docvqa
        self.train_items = docvqa.load_split("train")
        self.val_items = docvqa.load_split("val")
        self.test_items = docvqa.load_split("test")

    def build_messages(self, item: dict) -> list[dict]:
        return self._mod.build_messages(item, skill_content="")

    def image_paths(self, item: dict) -> list[str]:
        return self._mod.image_paths(item)

    def reward(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.docvqa import reward

        return reward(text, item)

    def metric(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.docvqa import reward

        return reward(text, item)

    def hard_metric(self, text: str, item: dict) -> float:
        from kvskill.rl.rewards.docvqa import hard_reward

        return hard_reward(text, item)


class CsqaTask(McqTask):
    name = "csqa"


class OpenBookQATask(McqTask):
    name = "openbookqa"


class ArcTask(McqTask):
    name = "arc"


class StarkPrimeTask(McqTask):
    name = "stark_prime"


class StarkMagTask(McqTask):
    name = "stark_mag"


class StarkMagSnipTask(McqTask):
    name = "stark_mag_snip"


class StarkPrimeDsTask(McqTask):
    name = "stark_prime_ds"


class StarkMagSnipDsTask(McqTask):
    name = "stark_mag_snip_ds"


class StarkPrimeTypeTask(McqTask):
    name = "stark_prime_type"


TASKS = {"livemath": LiveMathTask, "searchqa": SearchQATask,
         "csqa": CsqaTask, "openbookqa": OpenBookQATask, "arc": ArcTask,
         "docvqa": DocVQATask, "stark_prime": StarkPrimeTask,
         "stark_mag": StarkMagTask, "stark_mag_snip": StarkMagSnipTask,
         "stark_prime_type": StarkPrimeTypeTask,
         "stark_prime_ds": StarkPrimeDsTask, "stark_mag_snip_ds": StarkMagSnipDsTask}


def get_task(name: str, **kw):
    import inspect
    cls = TASKS[name]
    ok = set(inspect.signature(cls.__init__).parameters) - {"self"}
    return cls(**{k: v for k, v in kw.items() if k in ok})
