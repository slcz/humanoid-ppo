import time

import torch

import checkpoint
from ppo_torch import ActorCritic, PPO, compute_gae
from warp_env import WarpEnv

ENVS = 16384
STEPS = 24
ITERATIONS = 500
EPOCHS = 8
MINIBATCHES = 8
HIDDEN = 256
LEARNING_RATE = 3e-4
ENTROPY = 0.003
EVAL_ENVS = 64
EVAL_STEPS = 500
EVAL_EVERY = 25
CHECKPOINT_EVERY = 25
OBS_DIM = 69
ACT_DIM = 19

torch.manual_seed(0)
env = WarpEnv(ENVS)
eval_env = WarpEnv(EVAL_ENVS, auto_reset=False)
obs = env.reset()

net = ActorCritic(OBS_DIM, ACT_DIM, HIDDEN).cuda()
ppo = PPO(net, lr=LEARNING_RATE, epochs=EPOCHS, minibatches=MINIBATCHES, entropy=ENTROPY)

start_iteration = 0
remote = checkpoint.pull_file("latest.pt")
if remote:
    saved = torch.load(remote, map_location="cuda", weights_only=False)
    net.load_state_dict(saved["model"])
    ppo.opt.load_state_dict(saved["optimizer"])
    start_iteration = saved["iteration"] + 1
    print("resumed from iteration", start_iteration, flush=True)


def save(iteration):
    checkpoint.RUNS.mkdir(exist_ok=True)
    path = checkpoint.RUNS / "latest.pt"
    torch.save(
        {
            "model": net.state_dict(),
            "optimizer": ppo.opt.state_dict(),
            "iteration": iteration,
        },
        path,
    )
    try:
        checkpoint.push_file(path, "latest.pt")
    except Exception as error:
        print("checkpoint upload failed:", error, flush=True)


@torch.no_grad()
def evaluate():
    eval_obs = eval_env.reset()
    start_x = eval_env.qpos[:, 0].clone()
    total = torch.zeros(EVAL_ENVS, device="cuda")
    steps = torch.zeros(EVAL_ENVS, device="cuda")
    active = torch.ones(EVAL_ENVS, dtype=torch.bool, device="cuda")
    for _ in range(EVAL_STEPS):
        mean, _ = net(eval_obs)
        eval_obs, reward, done = eval_env.step(mean)
        total += reward * active.float()
        steps += active.float()
        active &= ~done
        if not active.any():
            break
    distance = (eval_env.qpos[:, 0] - start_x).mean()
    return total.mean(), steps.mean(), distance


def report_eval(label):
    ret, survival, distance = evaluate()
    print(label, round(float(ret), 1), "survival", round(float(survival), 1), "distance", round(float(distance), 2), flush=True)


report_eval("eval before")

for iteration in range(start_iteration, ITERATIONS):
    t0 = time.time()
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    for _ in range(STEPS):
        action, logp, value = net.act(obs)
        next_obs, reward, done = env.step(action)
        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(logp)
        val_buf.append(value)
        rew_buf.append(reward)
        done_buf.append(done)
        obs = next_obs

    obs_stack = torch.stack(obs_buf)
    act_stack = torch.stack(act_buf)
    logp_stack = torch.stack(logp_buf)
    val_stack = torch.stack(val_buf)
    rew_stack = torch.stack(rew_buf)
    done_stack = torch.stack(done_buf)

    last_value = net.vf(obs).squeeze(-1)
    adv, ret = compute_gae(rew_stack, val_stack, done_stack, last_value)
    adv = adv.reshape(-1)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    policy_loss, value_loss, entropy_loss, loss = ppo.update(
        obs_stack.reshape(-1, OBS_DIM),
        act_stack.reshape(-1, ACT_DIM),
        logp_stack.reshape(-1),
        adv,
        ret.reshape(-1),
    )
    print(
        iteration,
        "train_reward",
        round(float(rew_stack.mean()), 4),
        "pi_loss",
        round(float(policy_loss), 3),
        "vf_loss",
        round(float(value_loss), 3),
        "ent_loss",
        round(float(entropy_loss), 4),
        "loss",
        round(float(loss), 3),
        "sec",
        round(time.time() - t0, 2),
        flush=True,
    )

    if iteration % EVAL_EVERY == 0:
        report_eval("eval " + str(iteration))
    if iteration % CHECKPOINT_EVERY == 0:
        save(iteration)

report_eval("eval after")
save(ITERATIONS)
