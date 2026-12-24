from pathlib import Path

import mujoco
import numpy as np
from robot_descriptions import g1_mj_description

JOINTS = [
    f"{side}_{joint}_joint"
    for side in ("left", "right")
    for joint in (
        "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll",
        "shoulder_pitch", "shoulder_roll", "elbow",
    )
] + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
KNOTS = 4
VIDEO_TOLERANCE_RAD = 0.12
TOLERANCE = np.array([0.01, 0.01, 0.005, 0.005, 0.005, 0.04, 0.04, 0.04])
SETTLE_SECONDS = 1.0


class Robot:
    def __init__(self):
        scene = Path(g1_mj_description.MJCF_PATH).with_name("scene.xml")
        self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        self.data = mujoco.MjData(self.model)
        ids = [self.model.joint(name).id for name in JOINTS]
        self.joints = self.model.jnt_qposadr[ids]
        self.limits = self.model.jnt_range[ids].T
        self.actuated = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]
        self.feet = [self.model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.planted = self.data.xpos[self.feet[0]].copy()
        self.support = (self.data.contact.pos.mean(0) - self.data.xpos[self.feet].mean(0))[:2]

    def place(self, pose):
        pose = pose.copy()
        pose[:7] = 0, 0, 0, 1, 0, 0, 0
        self.data.qpos[:] = pose
        mujoco.mj_kinematics(self.model, self.data)
        turn = self.data.xmat[self.feet[0]].reshape(3, 3).T
        pose[:3] = self.planted - turn @ self.data.xpos[self.feet[0]]
        mujoco.mju_mat2Quat(pose[3:7], turn.flatten())
        self.data.qpos[:] = pose
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return pose

    def balance_and_stance(self, pose):
        self.place(pose)
        feet = self.data.xpos[self.feet]
        offset = self.data.subtree_com[0][:2] - feet.mean(0)[:2] - self.support
        yaw, roll, pitch = self.data.xmat[self.feet[1]][[3, 7, 6]]
        return np.array([*offset, *feet[1], yaw, roll, pitch])

    def stands(self, motion, seconds):
        if not np.isfinite(motion).all():
            raise ValueError("motion contains missing or infinite values")
        step = self.model.opt.timestep
        clock = np.arange(round((seconds + SETTLE_SECONDS) / step)) * step
        times = np.linspace(0, seconds, len(motion))
        targets = np.array([np.interp(clock, times, motion[:, j]) for j in self.actuated]).T
        start = self.place(motion[0])
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = start
        for target in targets:
            self.data.ctrl[:] = target
            mujoco.mj_step(self.model, self.data)
            upright = 1 - 2 * (self.data.qpos[4] ** 2 + self.data.qpos[5] ** 2)
            if not (upright > 0.7 and self.data.qpos[2] > 0.4):
                return False
        return True


def correct(robot, motion):
    size = KNOTS * len(JOINTS)
    where = np.linspace(0, KNOTS - 1, len(motion))
    blend = np.array([np.interp(where, np.arange(KNOTS), row) for row in np.eye(KNOTS)]).T
    frames = np.linspace(0, len(motion) - 1, 11).round().astype(int)
    change = np.zeros(size)
    goal = np.mean([robot.balance_and_stance(motion[f]) for f in frames], axis=0)
    goal[[0, 1, 6, 7]] = 0
    goal[4] = robot.planted[2]

    def apply():
        fixed = motion.copy()
        fixed[:, robot.joints] += blend @ change.reshape(KNOTS, -1)
        fixed[:, robot.joints] = np.clip(fixed[:, robot.joints], *robot.limits)
        return fixed

    for _ in range(4):
        fixed = apply()
        hessian = np.eye(size) / VIDEO_TOLERANCE_RAD**2
        gradient = change / VIDEO_TOLERANCE_RAD**2
        for f in frames:
            now = robot.balance_and_stance(fixed[f])
            slope = np.empty((len(now), len(JOINTS)))
            for j, joint in enumerate(robot.joints):
                nudged = fixed[f].copy()
                nudged[joint] += 1e-4
                slope[:, j] = (robot.balance_and_stance(nudged) - now) / 1e-4
            slope = np.kron(blend[f], slope / TOLERANCE[:, None])
            hessian += slope.T @ slope
            gradient += slope.T @ ((now - goal) / TOLERANCE)
        change = change - np.linalg.solve(hessian, gradient)
    return apply()


def rescue(robot, motion, seconds):
    fixed = correct(robot, motion)
    return fixed if robot.stands(fixed, seconds) else None
