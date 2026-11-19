import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "eval.npz"
data = np.load(path)
qpos = data["qpos"]
ctrl = data["ctrl"]
action = data["action"]
print(
    "file",
    path,
    "iteration",
    int(data["iteration"]),
    "frames",
    len(qpos),
    "mean_reward",
    round(float(data["reward"].mean()), 3),
    "mean_|ctrl|",
    round(float(np.abs(ctrl).mean()), 2),
)

model = mujoco.MjModel.from_xml_path("humanoid.xml")
sim = mujoco.MjData(model)
viewer = mujoco.viewer.launch_passive(model, sim)
viewer.cam.lookat[:] = [0.3, 0.0, 0.7]
viewer.cam.distance = 2.4
viewer.cam.azimuth = 90
viewer.cam.elevation = -5

while viewer.is_running():
    for i, q in enumerate(qpos):
        sim.qpos[:] = q
        sim.ctrl[:] = ctrl[i]
        mujoco.mj_forward(model, sim)
        viewer.cam.lookat[:] = [q[0], q[1], 0.7]
        w, qx, qy, qz = q[3], q[4], q[5], q[6]
        yaw = np.degrees(np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
        viewer.set_texts([
            (None, mujoco.mjtGridPos.mjGRID_TOPLEFT, f"step {i}", f"x {q[0]:.1f} y {q[1]:.1f}"),
            (None, mujoco.mjtGridPos.mjGRID_TOPRIGHT, f"yaw {yaw:.0f}", f"|a| {np.abs(action[i]).mean():.2f} |tau| {np.abs(ctrl[i]).mean():.0f}"),
        ])
        viewer.sync()
        time.sleep(1.0 / 30.0)
    time.sleep(1.0)
