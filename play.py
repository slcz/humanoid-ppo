import sys
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch

from ppo_torch import ActorCritic

XML = "humanoid.xml"
ACTION_SCALE = 0.4
FRAME_SKIP = 10
EPISODE_STEPS = 500
FALL_STEPS = 100

MODEL = mujoco.MjModel.from_xml_path(XML)
PELVIS = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
ACT_JOINT = MODEL.actuator_trnid[:, 0]
ACT_QPOS = MODEL.jnt_qposadr[ACT_JOINT]
ACT_QVEL = MODEL.jnt_dofadr[ACT_JOINT]
QPOS0 = MODEL.qpos0
CTRL_LOW = MODEL.actuator_ctrlrange[:, 0]
CTRL_HIGH = MODEL.actuator_ctrlrange[:, 1]

KP = np.array(
    [100, 40, 30, 30, 40, 30, 30, 250, 200, 250, 300, 300, 200, 250, 200, 250, 300, 300, 200],
    dtype=np.float32,
)
KD = 0.2 * np.sqrt(KP)
COMMAND = np.array([0.6, 0.0, 0.0], dtype=np.float32)


def obs(data, last_action):
    rot = data.xmat[PELVIS].reshape(3, 3)
    gravity = -rot[:, 2]
    return np.concatenate(
        [
            data.qvel[3:6] / 5.0,
            gravity,
            data.qvel[0:3] / 5.0,
            data.qpos[ACT_QPOS] - QPOS0[ACT_QPOS],
            data.qvel[ACT_QVEL] / 10.0,
            last_action,
            COMMAND,
        ]
    ).astype(np.float32)


def reset(data):
    data.qpos[:] = QPOS0
    data.qpos[0:2] += np.random.uniform(-0.01, 0.01, 2)
    data.qpos[7:] += np.random.uniform(-0.02, 0.02, 19)
    data.qvel[:] = np.random.randn(25) * 0.02
    mujoco.mj_forward(MODEL, data)


path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/humanoid_long500.pt"
state = torch.load(path, map_location="cpu", weights_only=False)
net = ActorCritic(69, 19, 256)
net.load_state_dict(state["model"])
net.eval()
print("loaded", path, "iteration", state["iteration"], flush=True)

data = mujoco.MjData(MODEL)
reset(data)
last_action = np.zeros(19, dtype=np.float32)
viewer = mujoco.viewer.launch_passive(MODEL, data)
viewer.cam.distance = 2.8
viewer.cam.azimuth = 90
viewer.cam.elevation = -5

step = 0
while viewer.is_running():
    with torch.no_grad():
        mean, _ = net(torch.from_numpy(obs(data, last_action)).unsqueeze(0))
    action = np.clip(mean.numpy()[0], -1.0, 1.0)

    target = QPOS0[ACT_QPOS] + ACTION_SCALE * action
    q = data.qpos[ACT_QPOS]
    qd = data.qvel[ACT_QVEL]
    data.ctrl[:] = np.clip(KP * (target - q) - KD * qd, CTRL_LOW, CTRL_HIGH)
    for _ in range(FRAME_SKIP):
        mujoco.mj_step(MODEL, data)

    last_action = action
    step += 1
    rot = data.xmat[PELVIS].reshape(3, 3)
    up = rot[2, 2]
    done = data.qpos[2] < 0.55 or up < 0.5 or step >= EPISODE_STEPS

    viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.7]
    viewer.set_texts([
        (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"step {step}", f"x {data.qpos[0]:.1f} y {data.qpos[1]:.1f}"),
        (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, f"up {up:.2f}", f"|a| {np.abs(action).mean():.2f}"),
    ])
    viewer.sync()
    time.sleep(1.0 / 50.0)

    if done:
        fell = data.qpos[2] < 0.55 or up < 0.5
        if fell:
            for _ in range(FALL_STEPS):
                data.ctrl[:] = 0.0
                for _ in range(FRAME_SKIP):
                    mujoco.mj_step(MODEL, data)
                viewer.cam.lookat[:] = [data.qpos[0], data.qpos[1], 0.4]
                viewer.set_texts([
                    (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, "falling", f"z {data.qpos[2]:.2f}"),
                ])
                viewer.sync()
                time.sleep(1.0 / 50.0)
        time.sleep(0.4)
        reset(data)
        last_action = np.zeros(19, dtype=np.float32)
        step = 0
