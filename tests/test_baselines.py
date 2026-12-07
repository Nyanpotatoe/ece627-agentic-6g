from gymnasium.utils.env_checker import check_env

from agentic6g import plans
from agentic6g.config import load_config
from agentic6g.controllers import make_controller
from agentic6g.controllers.ppo import train_ppo
from agentic6g.env import EdgeNetEnv
from agentic6g.gym_env import GymEdgeNet


def test_gym_env_checker():
    check_env(GymEdgeNet(load_config()), skip_render_check=True)


def test_static_always_static_idx():
    cfg = load_config()
    env, c = EdgeNetEnv(cfg, seed=0), make_controller("static", cfg)
    obs, done = env.reset(), False
    while not done:
        a = c.act(obs)
        assert a == plans.STATIC_IDX
        obs, _, done, _ = env.step(a)


def test_train_ppo_and_act(tmp_path):
    cfg = load_config()
    path = train_ppo(cfg, str(tmp_path / "m.zip"), total_steps=512)
    c = make_controller("ppo", cfg, model_path=path)
    env = EdgeNetEnv(cfg, seed=1)
    obs = env.reset()
    for _ in range(5):
        a = c.act(obs)
        assert 0 <= a < len(plans.PLANS)
        obs, _, _, _ = env.step(a)
