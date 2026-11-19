import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.pi = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        self.vf = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.logstd = nn.Parameter(torch.full((act_dim,), -1.2))
        nn.init.zeros_(self.pi[-1].weight)
        nn.init.zeros_(self.pi[-1].bias)

    def forward(self, obs):
        return self.pi(obs), self.vf(obs).squeeze(-1)

    def dist(self, obs):
        mean, value = self(obs)
        std = self.logstd.exp().expand_as(mean)
        return Normal(mean, std), value

    @torch.no_grad()
    def act(self, obs):
        dist, value = self.dist(obs)
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        return action, logp, value


class PPO:
    def __init__(self, net, lr=3e-4, epochs=4, minibatches=8, clip=0.2, entropy=0.003):
        self.net = net
        self.epochs = epochs
        self.minibatches = minibatches
        self.clip = clip
        self.entropy = entropy
        self.opt = torch.optim.Adam(net.parameters(), lr=lr, eps=1e-5)

    def update(self, obs, actions, logp_old, adv, ret):
        n = obs.shape[0]
        size = n // self.minibatches
        policy_losses, value_losses, entropy_losses, losses = [], [], [], []
        for _ in range(self.epochs):
            order = torch.randperm(n, device=obs.device)
            for i in range(self.minibatches):
                idx = order[i * size : (i + 1) * size]
                dist, value = self.net.dist(obs[idx])
                logp = dist.log_prob(actions[idx]).sum(-1)
                ratio = torch.exp(logp - logp_old[idx])
                clipped = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip)
                policy_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()
                value_loss = torch.mean((value - ret[idx]) ** 2)
                entropy = dist.entropy().sum(-1).mean()
                entropy_loss = -self.entropy * entropy
                loss = policy_loss + 0.5 * value_loss + entropy_loss
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()
                policy_losses.append(policy_loss.detach())
                value_losses.append(value_loss.detach())
                entropy_losses.append(entropy_loss.detach())
                losses.append(loss.detach())
        return (
            torch.stack(policy_losses).mean(),
            torch.stack(value_losses).mean(),
            torch.stack(entropy_losses).mean(),
            torch.stack(losses).mean(),
        )


@torch.no_grad()
def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = torch.zeros_like(rewards)
    gae = torch.zeros_like(last_value)
    for t in reversed(range(rewards.shape[0])):
        next_value = last_value if t == rewards.shape[0] - 1 else values[t + 1]
        not_done = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * next_value * not_done - values[t]
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
    return advantages, advantages + values
