import torch

from warp_env import step_reward

qpos = torch.zeros(1, 26)
qpos[0, 0] = 0.02
prev = torch.tensor([0.01])
action = torch.zeros(1, 19)
last = torch.zeros(1, 19)

reward = step_reward(qpos, prev, action, last, torch.tensor([False]), torch.tensor([False]))
assert abs(float(reward) - 0.01) < 1e-6

reward = step_reward(qpos, prev, action, last, torch.tensor([False]), torch.tensor([True]))
assert abs(float(reward)) < 1e-6

qpos[0, 0] = 0.0
reward = step_reward(qpos, prev, action, last, torch.tensor([False]), torch.tensor([True]))
assert abs(float(reward) + 0.01) < 1e-6
qpos[0, 0] = 0.02

action = torch.ones(1, 19)
reward = step_reward(qpos, prev, action, last, torch.tensor([False]), torch.tensor([False]))
assert abs(float(reward) - (0.01 - 0.19)) < 1e-6

reward = step_reward(qpos, prev, action, last, torch.tensor([True]), torch.tensor([False]))
assert abs(float(reward) - (0.01 - 0.19 - 2.0)) < 1e-6

print("reward tests passed")

from warp_env import floor_contact

geom = torch.tensor([[0, 12], [1, 2]])
world = torch.tensor([0, 1])
contacted = floor_contact(geom, world, torch.tensor([2]), 2)
assert contacted.tolist() == [True, False]

contacted = floor_contact(geom, world, torch.tensor([1]), 2)
assert contacted.tolist() == [True, False]

contacted = floor_contact(torch.tensor([[1, 2]]), torch.tensor([0]), torch.tensor([1]), 2)
assert contacted.tolist() == [False, False]
print("contact tests passed")
