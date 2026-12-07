"""Controller factory."""
from .static import StaticController

_AGENTIC = {  # name -> (use_memory, use_reflection)
    "agentic": (True, True), "agentic_nomem": (False, True),
    "agentic_norefl": (True, False), "agentic_mismatch": (True, True),
}


def make_controller(name, cfg, **kw):
    """Build a controller by name; kw: model_path (ppo, ppo_ft), mismatch (agentic_mismatch), memory (agentic*)."""
    if name == "static":
        return StaticController(cfg)
    if name in ("ppo", "ppo_ft"):
        from .ppo import PPOController
        return PPOController(cfg, kw["model_path"], name=name)
    if name in _AGENTIC:
        from .agentic.agent import AgenticController
        mem, refl = _AGENTIC[name]
        return AgenticController(cfg, use_memory=mem, use_reflection=refl, mismatch=kw.get("mismatch"),
                                 memory=kw.get("memory"))
    raise ValueError(f"unknown controller {name}")
