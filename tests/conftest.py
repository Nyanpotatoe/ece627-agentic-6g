import pytest

from agentic6g.config import load_config


@pytest.fixture
def cfg():
    """Default config shrunk for fast integration tests."""
    c = load_config()
    c["time"].update(decisions_per_episode=40, change_at=20)
    c["agent"]["warmup_episodes"] = 1
    c["ppo"]["total_steps"] = 256
    return c
