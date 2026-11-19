# Humanoid PPO with MuJoCo Warp

A from-scratch 19-DoF humanoid trained with PPO. Physics runs in `mujoco_warp` on an NVIDIA GPU; the policy and optimizer are PyTorch.

## Files

| file | purpose |
|---|---|
| `humanoid.xml` | 19-actuator humanoid + free joint |
| `warp_env.py` | Warp simulation, PD control, observations, reward, resets |
| `ppo_torch.py` | actor-critic, GAE, clipped PPO |
| `train_warp.py` | 16k-environment training loop, eval, HF checkpoints |
| `checkpoint.py` | HF upload/download |
| `record_eval.py` | run a checkpoint on Warp and save a trajectory |
| `replay.py` | play a recorded trajectory in MuJoCo (Mac-friendly) |
| `play.py` | run a checkpoint directly in MuJoCo C (local, approximate) |
| `check_reward.py` | reward/contact contract tests |

## Setup

Training requires Linux, an NVIDIA GPU, CUDA, and Python 3.12.

```bash
pip install -r requirements.txt
cp .env.example .env
```

Set `HF_MODEL_REPO` and `HF_TOKEN` in `.env` to enable checkpoint upload/download.

## Train

```bash
python train_warp.py
```

The main constants are at the top of `train_warp.py`:

```text
ENVS = 16384
STEPS = 24
ITERATIONS = 500
EPOCHS = 8
MINIBATCHES = 8
LEARNING_RATE = 3e-4
ENTROPY = 0.003
```

An episode is 500 control steps (10 s). A new checkpoint is written every 25 iterations to `runs/latest.pt` and uploaded as `latest.pt` when HF is configured. If a remote checkpoint exists, training resumes from it automatically; delete the remote/local checkpoint to start from scratch.

## Reward

```python
smooth = sum((action - last_action) ** 2)
dx = x_t - x_prev
gain = min(dx, 0) if flying else dx
reward = gain - 0.01 * smooth - 2.0 * terminated
```

- Falling or excessive tilt terminates the episode with `-2`.
- Flight does not terminate. Forward flight earns nothing; backward flight keeps its negative displacement.
- Floor contact is checked through the Warp contact list.
- The 10-second episode limits running away from the reward scale.

## Record and replay

On the Warp machine, record a deterministic rollout:

```bash
python record_eval.py runs/latest.pt eval.npz
```

Copy `eval.npz` to the Mac and play it:

```bash
.venv/bin/mjpython replay.py eval.npz
```

`replay.py` accepts any trajectory filename; without an argument it uses `eval.npz`.

## Play a checkpoint locally

PyTorch and MuJoCo C are enough to run the policy directly on a Mac:

```bash
pip install -r requirements-play.txt
.venv/bin/mjpython play.py checkpoints/humanoid_long500.pt
```

This runs the policy closed-loop in MuJoCo C, not Warp. The dynamics differ, so the behavior is approximate; use `record_eval.py` + `replay.py` when exact Warp playback is required.

## Notes

- Training is Warp/NVIDIA-only; the JAX/MJX implementation was the earlier fallback and is not part of this repository.
- The checkpoint files and recorded trajectories are not committed; they live in `checkpoints/` and `*.npz`.
