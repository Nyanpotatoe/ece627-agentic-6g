"""Optional LLM planner: picks among tool-verified safe plans; any failure returns None (guardrail).

Provider-neutral: posts to any chat-completions-style HTTP endpoint. Set agent.llm_url and
agent.llm_model in the config and put the key in the LLM_API_KEY environment variable.
"""
import json
import os
import urllib.request


def choose(context, candidates, cfg):
    """Ask the LLM to pick one candidate; return its plan_idx or None on any error or invalid answer."""
    try:
        a = cfg["agent"]
        msg = ("Pick the best network slicing plan for the next 100 ms.\nContext: %s\nCandidates: %s\n"
               'Reply with JSON only: {"plan_idx": int, "reason": str}. plan_idx must be one of the candidates.'
               % (json.dumps(context), json.dumps(candidates)))
        body = json.dumps({"model": a["llm_model"], "max_tokens": 200,
                           "messages": [{"role": "user", "content": msg}]}).encode()
        req = urllib.request.Request(a["llm_url"], body, {
            "Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "")})
        with urllib.request.urlopen(req, timeout=a.get("llm_timeout_s", 5.0)) as r:
            text = json.load(r)["choices"][0]["message"]["content"]
        idx = int(json.loads(text[text.index("{"): text.rindex("}") + 1])["plan_idx"])
        return idx if idx in {c["plan_idx"] for c in candidates} else None
    except Exception:
        return None
