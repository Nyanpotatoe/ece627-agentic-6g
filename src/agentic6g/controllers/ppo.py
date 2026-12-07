"""PPO baseline: train, fine-tune after a change, and act."""
import argparse
import copy
import glob
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from ..config import load_config
from ..gym_env import GymEdgeNet
from ..progress import Tracker


def _kw(cfg):
    p = cfg["ppo"]
    return {k: p[k] for k in ("lr", "n_steps", "batch_size", "gamma") if k in p}


CKPT_DIR = "models/ckpt"


class _Cb(BaseCallback):
    """Checkpoint every 10k steps and refresh the progress line every ~2k."""

    def __init__(self, prefix, target):
        super().__init__()
        self.prefix, self.target, self.last = prefix, target, 0
        self.trk = Tracker(f"train {prefix}", target, "steps")

    def _on_step(self):
        n = self.num_timesteps
        if n - self.last >= 2000:
            self.last = n
            self.trk.tick(done=n)
        if self.n_calls % 10000 == 0:
            os.makedirs(CKPT_DIR, exist_ok=True)
            self.model.save(f"{CKPT_DIR}/{self.prefix}_{n}_steps")
        return True


def _latest(prefix):
    """Newest checkpoint zip for prefix, or None."""
    f = glob.glob(f"{CKPT_DIR}/{prefix}_*_steps.zip")
    return max(f, key=lambda x: int(x.rsplit("_", 2)[1])) if f else None


def _learn(model, prefix, target):
    """Train until model.num_timesteps reaches target, checkpointing; clears checkpoints at the end."""
    model.learn(max(target - model.num_timesteps, 0), callback=_Cb(prefix, target), reset_num_timesteps=False)
    for f in glob.glob(f"{CKPT_DIR}/{prefix}_*_steps.zip"):
        os.remove(f)


def train_ppo(cfg, out_path=None, total_steps=None, seed=0):
    """Train PPO on nominal traffic without changes (resumes from checkpoints); save and return the .zip path."""
    out_path = out_path or f"models/ppo_seed{seed}.zip"
    prefix, ck = os.path.splitext(os.path.basename(out_path))[0], None
    ck = _latest(prefix)
    kw = _kw(cfg)
    if "lr" in kw:
        kw["learning_rate"] = kw.pop("lr")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    env = Monitor(GymEdgeNet(cfg), os.path.splitext(out_path)[0], override_existing=ck is None)
    model = PPO.load(ck, env=env) if ck else PPO("MlpPolicy", env, seed=seed, verbose=0, **kw)
    _learn(model, prefix, total_steps or cfg["ppo"]["total_steps"])
    model.save(out_path)
    return out_path


def finetune_ppo(cfg, base_path, change, load, steps=None, seed=0):
    """Continue training a base model on an env with the change active from t=0 (resumes from checkpoints)."""
    c = copy.deepcopy(cfg)
    c["time"]["change_at"] = 0  # reset() applies the change
    name = change["name"] if isinstance(change, dict) else change
    prefix = f"ppo_ft_{name}_{load}_seed{seed}"
    env, ck = GymEdgeNet(c, load=load, change=change), _latest(prefix)
    base = PPO.load(base_path)
    model = PPO.load(ck or base_path, env=env)
    model.set_random_seed(seed)
    _learn(model, prefix, base.num_timesteps + (steps or cfg["ppo"]["finetune_steps"]))
    out = f"models/{prefix}.zip"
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
