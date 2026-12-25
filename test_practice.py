import hashlib
import urllib.request

import mujoco
import numpy as np
import pytest

from practice import practise, refine
from tracker import CACHE, Tracker

URL = "https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset/resolve/main/g1/dance1_subject1.csv"
SHA256 = "e2a369e92e5ad076c5acffff7bce53157a0e6cd9e7e9f6a08dadfb1eb2928d8f"
UNSEEN = range(900, 908)
HEAD_ABOVE_TORSO_M = 0.45
UPRIGHT_HEAD_M = 0.85


@pytest.fixture(scope="session")
def robot():
    return Tracker()


@pytest.fixture(scope="session")
def recording(robot):
    path = CACHE.parent / "dance1_subject1.csv"
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(URL, timeout=60).read())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA256
    return np.loadtxt(path, delimiter=",")


def clip(robot, recording, second):
    part = recording[second * 30:second * 30 + 301]
    return robot.motion(30, part[:, :3], part[:, [6, 3, 4, 5]], part[:, 7:])


def head_height(robot, pose):
    data = mujoco.MjData(robot.model)
    data.qpos[:] = pose
    mujoco.mj_kinematics(robot.model, data)
    torso = robot.model.body("torso_link").id
    return (data.xpos[torso] + data.xmat[torso].reshape(3, 3) @ [0, 0, HEAD_ABOVE_TORSO_M])[2]


def upright(robot, motion, change=None):
    count = 0
    for conditions in UNSEEN:
        robot.vary(conditions)
        run = robot.follow(motion, change=change)
        count += len(run.poses) == len(motion.poses) and all(
            head_height(robot, pose) > UPRIGHT_HEAD_M for pose in run.poses[::5]
        )
    robot.vary(None)
    return count


def test_practice_turns_a_fall_into_standing_in_unseen_conditions(robot, recording):
    motion = clip(robot, recording, 30)
    before = upright(robot, motion)
    change = practise(robot, motion)
    after = upright(robot, motion, change)
    print(f"upright {before} -> {after} of {len(UNSEEN)}")
    assert before <= 1
    assert after >= 7
    joints = motion.poses[:, 7:] + change
    assert (joints >= robot.limits[0] - 1e-9).all() and (joints <= robot.limits[1] + 1e-9).all()
    assert np.degrees(np.abs(change).mean()) < 2


def test_practice_leaves_a_motion_that_already_works_alone(robot, recording):
    motion = clip(robot, recording, 0)
    assert upright(robot, motion) == len(UNSEEN)
    assert not practise(robot, motion).any()


def limb_heights(robot, poses):
    data = mujoco.MjData(robot.model)
    limbs = [
        robot.model.body(f"{side}_{part}_link").id
        for side in ("left", "right") for part in ("wrist_yaw", "elbow", "knee", "ankle_roll")
    ]
    heights = []
    for pose in poses:
        data.qpos[:] = pose
        mujoco.mj_kinematics(robot.model, data)
        heights.append(data.xpos[limbs, 2].copy())
    return np.array(heights)


def limb_error_cm(robot, motion, change=None):
    wanted, errors = limb_heights(robot, motion.poses), []
    for conditions in UNSEEN:
        robot.vary(conditions)
        run = robot.follow(motion, change=change)
        assert run.stood
        errors.append(np.abs(limb_heights(robot, run.poses) - wanted).mean() * 100)
    robot.vary(None)
    return np.mean(errors)


def test_refining_copies_more_closely_in_unseen_conditions(robot, recording):
    motion = clip(robot, recording, 0)
    before = limb_error_cm(robot, motion)
    after = limb_error_cm(robot, motion, refine(robot, motion))
    print(f"limb height error {before:.2f} -> {after:.2f} cm")
    assert after < 0.9 * before


@pytest.mark.parametrize("columns, value", [(12, np.nan), (slice(3, 7), 0)])
def test_missing_data_is_refused(robot, recording, columns, value):
    part = recording[:61].copy()
    part[30, columns] = value
    with pytest.raises(ValueError):
        robot.motion(30, part[:, :3], part[:, [6, 3, 4, 5]], part[:, 7:])
