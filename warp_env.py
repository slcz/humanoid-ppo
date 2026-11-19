import numpy as np
import torch
import mujoco
import mujoco_warp as mjw
import warp as wp

DEVICE = "cuda"
XML = "humanoid.xml"
FRAME_SKIP = 10
EPISODE_STEPS = 500
ACTION_SCALE = 0.4
NACONMAX = 64
NJMAX = 128

MODEL = mujoco.MjModel.from_xml_path(XML)
MJW_MODEL = mjw.put_model(MODEL)
MJW_MODEL.opt.warn_overflow = False

PELVIS = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
ACT_JOINT = MODEL.actuator_trnid[:, 0]
ACT_QPOS = MODEL.jnt_qposadr[ACT_JOINT]
ACT_QVEL = MODEL.jnt_dofadr[ACT_JOINT]
QPOS0 = MODEL.qpos0
FLOOR_GEOM = MODEL.geom("floor").id
CTRL_LOW = MODEL.actuator_ctrlrange[:, 0]
CTRL_HIGH = MODEL.actuator_ctrlrange[:, 1]

KP = np.array(
    [100, 40, 30, 30, 40, 30, 30, 250, 200, 250, 300, 300, 200, 250, 200, 250, 300, 300, 200],
    dtype=np.float32,
)
KD = 0.2 * np.sqrt(KP)

def step_reward(qpos, prev_x, action, last_action, terminated, flying):
    smooth = ((action - last_action) ** 2).sum(dim=1)
    dx = qpos[:, 0] - prev_x
    gain = torch.where(flying, dx.clamp(max=0.0), dx)
    return gain - 0.01 * smooth - 2.0 * terminated


def floor_contact(contact_geom, worldid, nacon, num_envs):
    active = torch.arange(contact_geom.shape[0], device=contact_geom.device) < nacon
    hits = active & (contact_geom == FLOOR_GEOM).any(dim=1)
    contacted = torch.zeros(num_envs, dtype=torch.bool, device=contact_geom.device)
    contacted[worldid[hits].long()] = True
    return contacted

class WarpEnv:
    def __init__(self, num_envs, auto_reset=True):
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.data = mjw.make_data(MODEL, nworld=num_envs, nconmax=NACONMAX, njmax=NJMAX)
        self.qpos = wp.to_torch(self.data.qpos)
        self.qvel = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.tau = torch.zeros(num_envs, 19, device=DEVICE)
        self.xmat = wp.to_torch(self.data.xmat)
        self.overflow = wp.to_torch(self.data.overflow)
        self.nacon = wp.to_torch(self.data.nacon)
        self.contact_geom = wp.to_torch(self.data.contact.geom)
        self.contact_worldid = wp.to_torch(self.data.contact.worldid)

        self.act_qpos = torch.tensor(ACT_QPOS, dtype=torch.long, device=DEVICE)
        self.act_qvel = torch.tensor(ACT_QVEL, dtype=torch.long, device=DEVICE)
        self.qpos0 = torch.tensor(QPOS0[ACT_QPOS], dtype=torch.float32, device=DEVICE)
        self.kp = torch.tensor(KP, dtype=torch.float32, device=DEVICE)
        self.kd = torch.tensor(KD, dtype=torch.float32, device=DEVICE)
        self.ctrl_low = torch.tensor(CTRL_LOW, dtype=torch.float32, device=DEVICE)
        self.ctrl_high = torch.tensor(CTRL_HIGH, dtype=torch.float32, device=DEVICE)
        self.command = torch.tensor([0.6, 0.0, 0.0], dtype=torch.float32, device=DEVICE)

        self.last_action = torch.zeros(num_envs, 19, device=DEVICE)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=DEVICE)
        self.start_x = torch.zeros(num_envs, device=DEVICE)
        self.prev_x = torch.zeros(num_envs, device=DEVICE)

        for _ in range(2):
            mjw.step(MJW_MODEL, self.data)
        wp.synchronize()
        with wp.ScopedCapture() as capture:
            for _ in range(FRAME_SKIP):
                mjw.step(MJW_MODEL, self.data)
        self.graph = capture.graph

        self.reset()

    def reset(self, ids=None):
        if ids is None:
            ids = torch.arange(self.num_envs, device=DEVICE)
        count = ids.numel()
        with torch.no_grad():
            self.qpos[ids, 0:2] = torch.rand(count, 2, device=DEVICE) * 0.02 - 0.01
            self.qpos[ids, 2] = 0.78
            self.qpos[ids, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=DEVICE)
            self.qpos[ids, 7:] = torch.rand(count, 19, device=DEVICE) * 0.04 - 0.02
            self.qvel[ids] = torch.randn(count, 25, device=DEVICE) * 0.02
            self.ctrl[ids] = 0.0
            self.last_action[ids] = 0.0
            self.step_count[ids] = 0
            self.start_x[ids] = self.qpos[ids, 0]
            self.prev_x[ids] = self.qpos[ids, 0]
        return self.obs()

    def obs(self):
        rot = self.xmat[:, PELVIS]
        gravity = -rot[:, 2, :]
        return torch.cat(
            [
                self.qvel[:, 3:6] / 5.0,
                gravity,
                self.qvel[:, 0:3] / 5.0,
                self.qpos[:, self.act_qpos] - self.qpos0,
                self.qvel[:, self.act_qvel] / 10.0,
                self.last_action,
                self.command.expand(self.num_envs, 3),
            ],
            dim=-1,
        )

    def step(self, action):
        action = torch.clamp(action, -1.0, 1.0)
        q = self.qpos[:, self.act_qpos]
        qd = self.qvel[:, self.act_qvel]
        target = self.qpos0 + ACTION_SCALE * action
        tau = torch.clamp(
            self.kp * (target - q) - self.kd * qd, self.ctrl_low, self.ctrl_high
        )
        self.tau = tau.detach()
        with torch.no_grad():
            self.ctrl.copy_(tau)
            wp.capture_launch(self.graph)
            wp.synchronize()

        rot = self.xmat[:, PELVIS]
        gravity = -rot[:, 2, :]
        up = -gravity[:, 2]
        contacted = floor_contact(
            self.contact_geom, self.contact_worldid, self.nacon, self.num_envs
        )
        flying = ~contacted
        terminated = (self.qpos[:, 2] < 0.55) | (up < 0.50)
        timeout = self.step_count + 1 >= EPISODE_STEPS
        done = terminated | timeout
        reward = step_reward(
            self.qpos, self.prev_x, action, self.last_action, terminated, flying
        )

        with torch.no_grad():
            self.prev_x.copy_(self.qpos[:, 0])
            self.last_action.copy_(action)
            self.step_count += 1
            if self.auto_reset:
                indices = done.nonzero(as_tuple=False).flatten()
                if indices.numel():
                    self.reset(indices)

        return self.obs(), reward, done
