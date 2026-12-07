"""Optional LLM planner: picks among tool-verified safe plans; any failure returns None (guardrail)."""
import json


def choose(context, candidates, cfg):
    """Ask the Messages API to pick one candidate; return its plan_idx or None on any error or invalid answer."""
    try:
        import anthropic  # lazy: only needed when use_llm is on
        a = cfg["agent"]
        msg = ("Pick the best network slicing plan for the next 100 ms.\nContext: %s\nCandidates: %s\n"
               'Reply with JSON only: {"plan_idx": int, "reason": str}. plan_idx must be one of the candidates.'
               % (json.dumps(context), json.dumps(candidates)))
        r = anthropic.Anthropic(timeout=a.get("llm_timeout_s", 5.0)).messages.create(
            model=a["llm_model"], max_tokens=200, messages=[{"role": "user", "content": msg}])
        text = r.content[0].text
        idx = int(json.loads(text[text.index("{"): text.rindex("}") + 1])["plan_idx"])
        return idx if idx in {c["plan_idx"] for c in candidates} else None
    except Exception:
        return None
