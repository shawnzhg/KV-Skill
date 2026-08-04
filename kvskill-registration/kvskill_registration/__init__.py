"""Load-on-demand KV skills via an external associative-memory branch."""

__all__ = [
    "KVSkill", "derive_skill", "injection_layers",
    "ModelInterface", "ExternalSkillInjector",
]


_LAZY = {
    "KVSkill": ("kvskill_registration.skill", "KVSkill"),
    "derive_skill": ("kvskill_registration.derive", "derive_skill"),
    "injection_layers": ("kvskill_registration.derive", "injection_layers"),
    "ModelInterface": ("kvskill_registration.interface", "ModelInterface"),
    "ExternalSkillInjector": ("kvskill_registration.injector", "ExternalSkillInjector"),
}


def __getattr__(name):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value
