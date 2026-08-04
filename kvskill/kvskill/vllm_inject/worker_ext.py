
"""Worker extension for the kvskill op_server."""
from __future__ import annotations

import os as _os


from kvskill.vllm_inject import op_patch as _op_patch


if _os.environ.get("KVSKILL_GPTOSS_PATCH"):
    from kvskill.vllm_inject import op_patch_gptoss as _op_patch_gptoss


if _os.environ.get("KVSKILL_GLM_PATCH"):
    from kvskill.vllm_inject import op_patch_glm as _op_patch_glm


if _os.environ.get("KVSKILL_GDN_PATCH"):
    from kvskill.vllm_inject import op_patch_gdn as _op_patch_gdn


class KvskillWorkerExtension:
    def kvskill_reload_theta(self, path: str) -> int:
        from kvskill.vllm_inject.skill_connector import reload_theta

        return reload_theta(str(path))
