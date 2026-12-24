import numpy as np

MOVABLE = np.r_[np.arange(15), 15, 16, 22, 23]
FIRST_GUESS_RAD = np.r_[np.full(12, 0.12), np.full(3, 0.08), np.full(4, 0.2)]
KNOT_FRAMES = 15
AFTER_FALL_FRAMES = 60
REWIND_FRAMES = {75: 125, 125: 40, 40: 75}
DRILLS = 5
TRIES = 16
ROUNDS = 4
KEEP = 4
MAX_RUNS = 800


def spread(knots, first, last, frames):
    change = np.zeros((frames, 29))
    knots = np.pad(knots, ((1, 1), (0, 0)))
    place = np.linspace(0, len(knots) - 1, last - first)
    before = np.minimum(place.astype(int), len(knots) - 2)
    share = (place - before)[:, None]
    change[first:last, MOVABLE] = knots[before] * (1 - share) + knots[before + 1] * share
    return change


def practise(robot, motion, seed=0):
    chance = np.random.default_rng(seed)
    joints = motion.poses[:, 7:]
    frames, last = len(joints), len(joints) - 1
    drills = [None, *chance.integers(1 << 30, size=DRILLS)]
    runs, rewind = 0, 75

    def within_limits(change):
        return np.clip(joints + change, *robot.limits) - joints

    def drill(change):
        results = []
        for conditions in drills:
            robot.vary(conditions)
            results.append(robot.follow(motion, change=change, record=True))
        return results

    def score(results):
        return sum(run.stood for run in results), sum(run.end for run in results)

    learned = np.zeros((frames, 29))
    results = drill(learned)
    runs += len(drills)
    while runs < MAX_RUNS and not all(run.stood for run in results):
        fall = min(run.end for run in results if not run.stood)
        first, stop = max(0, fall - rewind), min(last, fall + AFTER_FALL_FRAMES)
        starts = [run.states[first] for run in results if len(run.states) > first]
        shape = max(3, (stop - first) // KNOT_FRAMES), len(MOVABLE)
        middle, width = np.zeros(shape), np.tile(FIRST_GUESS_RAD, (shape[0], 1))
        for _ in range(ROUNDS):
            guesses = middle + width * chance.standard_normal((TRIES, *shape))
            guesses[0] = middle
            trials = [(starts[chance.integers(len(starts))], int(chance.integers(1 << 30))) for _ in range(2)]
            costs = np.zeros(TRIES)
            for index, guess in enumerate(guesses):
                change = within_limits(learned + spread(guess, first, stop, frames))
                for start, conditions in trials:
                    robot.vary(conditions)
                    run = robot.follow(motion, start, first, stop, change)
                    costs[index] += (stop - run.end) / 10 + 3 * run.error + 2 * np.abs(guess).mean() + 3 * (not run.stood)
                    runs += 1
            best = guesses[np.argsort(costs)[:KEEP]]
            middle = 0.3 * middle + 0.7 * best.mean(0)
            width = 0.3 * width + 0.7 * best.std(0) + 0.01
        change = within_limits(learned + spread(middle, first, stop, frames))
        attempt = drill(change)
        runs += len(drills)
        if score(attempt) > score(results):
            learned, results, rewind = change, attempt, 75
        else:
            rewind = REWIND_FRAMES[rewind]
    robot.vary(None)
    return learned
