import subprocess
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime

SOURCE = "https://github.com/NVlabs/ProtoMotions"
COMMIT = "ad3be4df7d0841c30d2cb1e26d2a60262ce43b6d"
CACHE = Path.home() / ".cache/predator/ProtoMotions"
POLICY = "data/pretrained_models/motion_tracker/g1-bones-deploy/compiled_models"
ASSETS = "protomotions/data/assets"
HZ = 50
SUBSTEPS = 20
LOOKAHEAD = np.array([1, 2, 4, 8])
START_IN_AIR_M = 0.05
FALLEN_HEIGHT_M = 0.40
FALLEN_TILT_DEG = 60
FALLEN_GRACE_FRAMES = 25
PUSH_EVERY_FRAMES = 25
PUSH_M_PER_S = 0.06
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
XYZW = [1, 2, 3, 0]


@dataclass
class Motion:
    poses: np.ndarray
    speeds: np.ndarray
    torso: np.ndarray
    may_lie: np.ndarray


@dataclass
class Run:
    end: int
    stood: bool
    error: float
    poses: np.ndarray
    states: list


def fetch():
    if not (CACHE / POLICY / "unified_pipeline.onnx").exists():
        git = ["git", "-C", str(CACHE)]
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", SOURCE, str(CACHE)], check=True)
        folders = [POLICY, f"{ASSETS}/mjcf", f"{ASSETS}/mesh/G1"]
        subprocess.run([*git, "sparse-checkout", "set", *folders], check=True)
        subprocess.run([*git, "checkout", COMMIT], check=True)
    return CACHE


def fallen(poses):
    _, x, y, _ = np.moveaxis(poses[..., 3:7], -1, 0)
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))
    return (poses[..., 2] < FALLEN_HEIGHT_M) | (tilt > FALLEN_TILT_DEG)


class Tracker:
    def __init__(self):
        files = fetch()
        spec = mujoco.MjSpec.from_file(str(files / ASSETS / "mjcf/g1_holo_compat.xml"))
        if not any(geom.name == "floor" for geom in spec.geoms):
            spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05])
        self.model = model = spec.compile()
        model.opt.timestep = 1 / (HZ * SUBSTEPS)
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET
        model.jnt_stiffness[:] = model.dof_damping[:] = model.dof_frictionloss[:] = 0
        model.actuator_ctrllimited[:] = 0
        model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
        self.data = mujoco.MjData(model)
        self.torso = model.body("torso_link").id
        self.limits = model.jnt_range[1:].T
        self.solid = [
            i for i in range(model.ngeom)
            if model.geom_contype[i] and model.geom_bodyid[i]
            or "_foot" in model.geom(i).name and model.geom(i).name.endswith("_collision")
        ]
        self.usual = model.geom_friction.copy(), model.body_mass.copy(), model.body_inertia.copy()
        self.pushes = None
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        policy = files / POLICY / "unified_pipeline.onnx"
        self.policy = onnxruntime.InferenceSession(str(policy), options, providers=["CPUExecutionProvider"])

    def motion(self, fps, position, rotation_wxyz, joints):
        source = np.hstack([position, rotation_wxyz, joints]).astype(float)
        turn = source[:, 3:7]
        length = np.linalg.norm(turn, axis=1, keepdims=True)
        if not np.isfinite(source).all() or not length.all():
            raise ValueError("motion contains missing, infinite or zero-length values")
        turn /= length
        turn *= np.cumprod(np.r_[1, np.where((turn[1:] * turn[:-1]).sum(1) < 0, -1, 1)])[:, None]
        source = np.hstack([source, np.gradient(source[:, 7:], 1 / fps, axis=0)])
        time = np.arange(int((len(source) - 1) / fps * HZ + 1e-6) + 1) * fps / HZ
        before = np.minimum(time.astype(int), len(source) - 2)
        source = source[before] + (source[before + 1] - source[before]) * (time - before)[:, None]
        source[:, 3:7] /= np.linalg.norm(source[:, 3:7], axis=1, keepdims=True)
        poses, speeds = source[:, :36], source[:, 36:]
        torso = np.empty((len(poses), 4))
        for frame, pose in enumerate(poses):
            self.data.qpos[:] = pose
            mujoco.mj_kinematics(self.model, self.data)
            torso[frame] = self.data.xquat[self.torso]
        lying = np.pad(fallen(poses), FALLEN_GRACE_FRAMES)
        may_lie = np.lib.stride_tricks.sliding_window_view(lying, 2 * FALLEN_GRACE_FRAMES + 1).any(1)
        return Motion(poses, speeds, torso, may_lie)

    def vary(self, seed):
        model = self.model
        model.geom_friction[:], model.body_mass[:], model.body_inertia[:] = self.usual
        self.pushes = None
        if seed is not None:
            chance = np.random.default_rng(seed)
            model.geom_friction[:, 0] *= chance.uniform(0.7, 1.3)
            weight = chance.uniform(0.9, 1.1, model.nbody)
            model.body_mass[:] *= weight
            model.body_inertia[:] *= weight[:, None]
            self.pushes = chance

    def lowest_point(self, pose):
        model, data = self.model, self.data
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        capsule = model.geom_type[self.solid] == mujoco.mjtGeom.mjGEOM_CAPSULE
        half = np.where(capsule, model.geom_size[self.solid, 1], 0) * np.abs(data.geom_xmat[self.solid, 8])
        return (data.geom_xpos[self.solid, 2] - model.geom_size[self.solid, 0] - half).min()

    def shape(self, poses):
        model, data = self.model, self.data
        bodies = np.empty((len(poses), model.nbody - 1, 3))
        for frame, pose in enumerate(poses):
            data.qpos[:] = pose
            data.qpos[:2] = 0
            mujoco.mj_kinematics(model, data)
            w, x, y, z = pose[3:7]
            heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            cos, sin = np.cos(heading), np.sin(heading)
            bodies[frame] = data.xpos[1:]
            bodies[frame, :, :2] = (bodies[frame, :, :2] - bodies[frame, 0, :2]) @ [[cos, -sin], [sin, cos]]
        return bodies

    def begin(self, motion):
        model, data, first = self.model, self.data, motion.poses[0]
        mujoco.mj_resetData(model, data)
        gap = self.lowest_point(first)
        data.qpos[2] -= gap if gap < START_IN_AIR_M else 0
        mujoco.mj_differentiatePos(model, data.qvel, 1 / HZ, first, motion.poses[1])
        data.qvel[6:] = motion.speeds[0]
        mujoco.mj_forward(model, data)
        return self.state(np.zeros(29))

    def state(self, action):
        values = np.empty(mujoco.mj_stateSize(self.model, STATE))
        mujoco.mj_getState(self.model, self.data, values, STATE)
        return values, action.copy()

    def follow(self, motion, start=None, first=0, last=None, change=None, record=False):
        model, data = self.model, self.data
        last = len(motion.poses) - 1 if last is None else last
        values, action = self.begin(motion) if start is None else start
        mujoco.mj_setState(model, data, values, STATE)
        mujoco.mj_forward(model, data)
        joints, speeds = motion.poses[:, 7:], motion.speeds
        if change is not None:
            joints, speeds = joints + change, speeds + np.gradient(change, 1 / HZ, axis=0)
        poses, states, error = [data.qpos.copy()], [self.state(action)] if record else [], 0.0
        for frame in range(first, last):
            ahead = np.minimum(frame + LOOKAHEAD, len(joints) - 1)
            if self.pushes is not None and frame % PUSH_EVERY_FRAMES == 0:
                data.qvel[:2] += self.pushes.normal(0, PUSH_M_PER_S, 2)
            sensed = {
                "mimic_future_anchor_rot": motion.torso[ahead][None][..., XYZW],
                "mimic_future_dof_pos": joints[ahead][None],
                "mimic_future_dof_vel": speeds[ahead][None],
                "current_anchor_rot": data.xquat[self.torso][None, XYZW],
                "current_dof_pos": data.qpos[None, 7:],
                "current_dof_vel": data.qvel[None, 6:],
                "current_root_local_ang_vel": data.qvel[None, 3:6],
                "processed_action_history": action[None, None],
            }
            wanted, stiffness, damping = self.policy.run(
                ["joint_pos_targets", "stiffness_targets", "damping_targets"],
                {name: value.astype(np.float32) for name, value in sensed.items()},
            )
            action = wanted[0]
            model.actuator_gainprm[:, 0] = stiffness[0]
            model.actuator_biasprm[:, 1], model.actuator_biasprm[:, 2] = -stiffness[0], -damping[0]
            data.ctrl[:] = action
            mujoco.mj_step(model, data, SUBSTEPS)
            poses.append(data.qpos.copy())
            if record:
                states.append(self.state(action))
            broken = not np.isfinite(data.qpos).all()
            if broken or fallen(data.qpos) and not motion.may_lie[frame + 1]:
                return Run(frame + 1, False, error / (frame + 1 - first), np.array(poses), states)
            error += np.abs(data.qpos[7:] - motion.poses[frame + 1, 7:]).mean()
        return Run(last, True, error / max(1, last - first), np.array(poses), states)
