"""Static baseline: always the fixed plan."""
from .. import plans


class StaticController:
    """Always returns plans.STATIC_IDX."""
    name = "static"

    def __init__(self, cfg):
        pass

    def reset(self):
        pass

    def act(self, obs):
        return plans.STATIC_IDX

    def observe(self, obs, action, reward, info):
        pass
