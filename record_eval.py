import sys

import numpy as np
import torch

from ppo_torch import ActorCritic
from warp_env import WarpEnv, EPISODE_STEPS

torch.manual_seed(0)
np.random.seed(0)

checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "runs/latest.pt"
output_path = sys.argv[2] if len(sys.argv) > 2 else "eval.npz"

state = torch.load(checkpoint_path, map_location="cuda", weights_only=False)
print("checkpoint", checkpoint_path, "iteration", state["iteration"], flush=True)
net = ActorCritic(69, 19, 256).cuda()
net.load_state_dict(state["model"])
net.eval()

FALL_STEPS = 100

env = WarpEnv(1, auto_reset=False)
obs = env.reset()
qpos, actions, taus, rewards, dones = [], [], [], [], []


def record(action):
    qpos.append(env.qpos[0].detach().cpu().numpy().copy())
    actions.append(action[0].detach().cpu().numpy().copy())
    taus.append(env.tau[0].detach().cpu().numpy().copy())
    rewards.append(float(reward[0]))
    dones.append(bool(done[0]))


for t in range(1000):
    with torch.no_grad():
        mean, _ = net(obs)
        action = torch.clamp(mean, -1.0, 1.0)
    obs, reward, done = env.step(action)
    record(action)
    if done:
        if t < EPISODE_STEPS - 1:
            zero = torch.zeros(1, 19, device="cuda")
            for _ in range(FALL_STEPS):
                obs, reward, done = env.step(zero)
                record(zero)
        break

np.savez(
    output_path,
    qpos=np.stack(qpos),
    action=np.stack(actions),
    ctrl=np.stack(taus),
    reward=np.array(rewards),
    done=np.array(dones),
    iteration=state["iteration"],
)
print("saved", output_path, "frames", len(qpos), "done", dones[-1], flush=True)
