"""PPO baseline: train, fine-tune after a change, and act."""
import argparse
import copy
import os

from stable_baselines3 import PPO

from ..config import load_config
from ..gym_env import GymEdgeNet


def _kw(cfg):
    p = cfg["ppo"]
    return {k: p[k] for k in ("lr", "n_steps", "batch_size", "gamma") if k in p}


def train_ppo(cfg, out_path=None, total_steps=None, seed=0):
    """Train PPO on nominal traffic without changes; save and return the .zip path."""
    out_path = out_path or f"models/ppo_seed{seed}.zip"
    kw = _kw(cfg)
    if "lr" in kw:
        kw["learning_rate"] = kw.pop("lr")
    model = PPO("MlpPolicy", GymEdgeNet(cfg), seed=seed, verbose=0, **kw)
    model.learn(total_steps or cfg["ppo"]["total_steps"])
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    model.save(out_path)
    return out_path


def finetune_ppo(cfg, base_path, change, load, steps=None, seed=0):
    """Continue training a base model on an env with the change active from t=0."""
    c = copy.deepcopy(cfg)
    c["time"]["change_at"] = 1  # env applies changes after the step that reaches this t
    model = PPO.load(base_path, env=GymEdgeNet(c, load=load, change=change))
    model.set_random_seed(seed)
    model.learn(steps or cfg["ppo"]["finetune_steps"], reset_num_timesteps=False)
    name = change["name"] if isinstance(change, dict) else change
    out = f"models/ppo_ft_{name}_{load}_seed{seed}.zip"
    os.makedirs("models", exist_ok=True)
    model.save(out)
    return out


class PPOController:
    """Deterministic policy on obs['vec']."""

    def __init__(self, cfg, model_path, name="ppo"):
        self.model = PPO.load(model_path, device="cpu")
        self.name = name

    def reset(self):
        pass

    def act(self, obs):
        a, _ = self.model.predict(obs["vec"], deterministic=True)
        return int(a)

    def observe(self, obs, action, reward, info):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--finetune", action="store_true")
    ap.add_argument("--change")
    ap.add_argument("--load", default="nominal")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = load_config()
    if a.train:
        print(train_ppo(cfg, None, a.steps, a.seed))
    if a.finetune:
        print(finetune_ppo(cfg, f"models/ppo_seed{a.seed}.zip", a.change, a.load, a.steps, a.seed))
