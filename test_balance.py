from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from balance import JOINTS, Robot, rescue

SECONDS = 4.0
FRAMES = 41
CAMERA = np.array([3.0, 0.0, 1.0])
FOCAL_PX = 600.0
PIXEL_NOISE = 4.0
BLIND_ERROR_RAD = 0.12
ERROR_CHANGES = [1, 3, 6, 9]
WORKERS = 3
SEEN = [
    f"{side}_{part}"
    for side in ("left", "right")
    for part in (
        "hip_roll_link", "knee_link", "ankle_roll_link",
        "shoulder_roll_link", "elbow_link", "wrist_yaw_link",
    )
] + ["pelvis", "torso_link"]


def points(robot, pose):
    robot.place(pose)
    return robot.data.xpos[[robot.model.body(name).id for name in SEEN]].copy()


def pixels(robot, pose):
    ray = points(robot, pose) - CAMERA
    return FOCAL_PX * ray[:, 1:] / -ray[:, :1]


def squat(robot, seed):
    rng = np.random.default_rng(seed)
    depth, reach, lean = rng.uniform((0.4, 0.2, -0.025), (1.0, 1.0, 0.025))
    at = {name: i for name, i in zip(JOINTS, robot.joints)}

    def pose(phase):
        q = robot.model.key_qpos[0].copy()
        knee = 0.25 + 0.75 * depth * phase
        low, high = -2.2, 0.6
        for _ in range(30):
            hip = (low + high) / 2
            for side in ("left", "right"):
                q[at[f"{side}_knee_joint"]] = knee
                q[at[f"{side}_hip_pitch_joint"]] = hip
                q[at[f"{side}_ankle_pitch_joint"]] = -knee - hip
                q[at[f"{side}_shoulder_pitch_joint"]] = 0.2 - 1.2 * reach * phase
                q[at[f"{side}_elbow_joint"]] = 1.28 - 0.6 * reach * phase
            q[at["waist_pitch_joint"]] = 0.15 * depth * phase
            ahead = robot.balance_and_stance(q)[0] > lean
            low, high = (low, hip) if ahead else (hip, high)
        return q

    return np.array([pose(np.sin(np.pi * t) ** 2) for t in np.linspace(0, 1, FRAMES)])


def unseen(robot, pose):
    here = pixels(robot, pose)
    slope = np.empty((here.size, len(JOINTS)))
    for j, joint in enumerate(robot.joints):
        nudged = pose.copy()
        nudged[joint] += 1e-4
        slope[:, j] = (pixels(robot, nudged) - here).ravel() / 1e-4
    known = slope.T @ slope / PIXEL_NOISE**2 + np.eye(len(JOINTS)) / BLIND_ERROR_RAD**2
    return np.linalg.cholesky(np.linalg.inv(known))


def misread(robot, motion, seed):
    rng = np.random.default_rng(seed)
    knots = np.linspace(0, FRAMES - 1, ERROR_CHANGES[seed % len(ERROR_CHANGES)]).round().astype(int)
    error = [1.5 * unseen(robot, motion[k]) @ rng.standard_normal(len(JOINTS)) for k in knots]
    wrong = motion.copy()
    for j, joint in enumerate(robot.joints):
        wrong[:, joint] += np.interp(np.arange(FRAMES), knots, np.array(error)[:, j])
    return wrong


def error_mm(robot, motion, truth):
    pairs = [points(robot, a) - points(robot, b) for a, b in zip(motion, truth)]
    return 1000 * np.linalg.norm(pairs, axis=2).mean()


def trial(seed):
    robot = Robot()
    truth = squat(robot, seed)
    wrong = misread(robot, truth, seed + 10000)
    fixed = rescue(robot, wrong, SECONDS)
    kept = rescue(robot, truth, SECONDS)
    result = {
        "truth_stands": robot.stands(truth, SECONDS),
        "wrong_stands": robot.stands(wrong, SECONDS),
        "rescued": fixed is not None,
        "wrong_mm": error_mm(robot, wrong, truth),
        "harm_mm": np.inf if kept is None else error_mm(robot, kept, truth),
    }
    if fixed is not None:
        low, high = robot.limits
        angles = fixed[:, robot.joints]
        result["fixed_mm"] = error_mm(robot, fixed, truth)
        result["in_limits"] = bool(((angles >= low) & (angles <= high)).all())
    return result


def run(seeds):
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(trial, seeds))


@pytest.fixture(scope="module")
def trials():
    return run(range(1000, 1040))


def test_true_motions_stand_and_misread_ones_fall(trials):
    assert all(t["truth_stands"] for t in trials)
    assert sum(t["wrong_stands"] for t in trials) <= 2


def test_rescues_misread_motions(trials):
    fell = [t for t in trials if not t["wrong_stands"]]
    assert sum(t["rescued"] for t in fell) >= 0.95 * len(fell)


def test_rescued_motions_are_closer_to_the_truth(trials):
    saved = [t for t in trials if t["rescued"]]
    assert np.mean([t["fixed_mm"] for t in saved]) < 0.75 * np.mean([t["wrong_mm"] for t in saved])


def test_rescued_motions_respect_joint_limits(trials):
    assert all(t["in_limits"] for t in trials if t["rescued"])


def test_correct_motions_are_barely_changed(trials):
    assert max(t["harm_mm"] for t in trials) < 30


def test_missing_data_is_refused():
    robot = Robot()
    motion = squat(robot, 0)
    motion[5, robot.joints[0]] = np.nan
    for judge in (robot.stands, lambda *clip: rescue(robot, *clip)):
        with pytest.raises(ValueError):
            judge(motion, SECONDS)
