"""KV-Skill: agent skills as a fixed-size, trainable residual-stream artifact."""
import os as _os

_ROOT = _os.environ.setdefault(
    "KVSKILL_ROOT",
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
)

_os.environ.setdefault("CARTRIDGES_DIR", _os.path.join(_ROOT, "third_party", "cartridges"))
_os.environ.setdefault("CARTRIDGES_OUTPUT_DIR", _os.path.join(_ROOT, "runs", "cartridges"))
