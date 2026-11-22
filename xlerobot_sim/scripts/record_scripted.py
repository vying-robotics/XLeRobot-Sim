#!/usr/bin/env python3
"""Record scripted two-handed hold-and-place demos in the MuJoCo twin as a LeRobot dataset

Each episode places the box and a green target pad at random,
    then the script grasps both ends of the box, lifts it, carries it onto the pad,
    sets it down and releases it. 

Only episodes that succeed are saved.
The dataset has the real robot's features (hold_place_env.py),
    so it trains and mixes like real recordings.

    python scripts/record_scripted.py --episodes 50 --repo-id local/xlerobot_sim_hold_place
    python scripts/record_scripted.py --view        # watch scripted episodes, nothing recorded
"""

import argparse
import math
import os
import shutil
import sys
import time

if "--view" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering

import numpy as np

import hold_place_env as env_mod
from hold_place_env import FPS, TASK, HoldPlaceEnv
from scripted_lift import JAW_CLOSED, JAW_OPEN, LIFT, TIP_ABOVE_TABLE, TIP_END_INSET, TIP_FRONT_GAP, TwinArms

# Phase durations (s), each scaled by a random factor per episode
PHASES = (("above", 1.0), ("lower", 1.2),
          ("close", 0.8), ("lift", 1.2),
          ("carry", 1.6), ("place", 1.2),
          ("release", 1.0), ("retract", 1.0))
DURATION_JITTER = 0.15
FINAL_HOLD = 2.0  # s hold still at the end (jaws open, arms retracted), so policy learns to stop instead of re-grasping


class ScriptedHoldPlace:
    """Plans an episode's joint-space waypoints from the box and target layout"""

    def __init__(self, env: HoldPlaceEnv):
        self.env = env
        self.arms = TwinArms(env.m)

    def tip_targets(self, center: np.ndarray, yaw: float, z: float) -> dict[str, np.ndarray]:
        hx, hy, _ = self.env.box_half
        rot = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        out = {}
        for chain, side in (("L", 1.0), ("R", -1.0)):
            xy = center + rot @ np.array([-(hx + TIP_FRONT_GAP), side * (hy - TIP_END_INSET)])
            out[chain] = np.array([xy[0], xy[1], z])
        return out

    def plan(self, layout: dict, rng: np.random.Generator) -> list[tuple[str, np.ndarray, float]] | None:
        """[(phase, 12 twin joint targets, duration)], or None if a waypoint is out of reach."""
        bx, by, yaw = layout["box"]
        box, target = np.array([bx, by]), np.array(layout["target"])

        low = self.env.table_top + TIP_ABOVE_TABLE
        high = low + LIFT

        open_dir = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        where = {"above": (box, high, JAW_OPEN), "lower": (box, low, JAW_OPEN),
                 "close": (box, low, JAW_CLOSED), "lift": (box, high, JAW_CLOSED),
                 "carry": (target, high, JAW_CLOSED), "place": (target, low, JAW_CLOSED),
                 "release": (target, low, JAW_OPEN), "retract": (target, high, JAW_OPEN)}

        self.arms.ik.qpos[:] = self.env.d.qpos
        q = {c: self.env.d.ctrl[self.arms.acts[c][:5]].copy() for c in "LR"}
        plan = []
        for name, duration in PHASES:
            center, z, jaw = where[name]
            targets = self.tip_targets(center, yaw, z)
            twin = np.zeros(12)

            for k, chain in enumerate("LR"):
                q[chain], err = self.arms.solve(chain, targets[chain], q[chain], open_dir=open_dir)
                if err > 0.005:
                    return None
                twin[6 * k:6 * k + 5], twin[6 * k + 5] = q[chain], jaw

            plan.append((name, twin, duration * rng.uniform(1 - DURATION_JITTER, 1 + DURATION_JITTER)))
        return plan


def run_episode(env: HoldPlaceEnv, script: ScriptedHoldPlace, rng, on_frame) -> tuple[bool, dict, int]:
    """Reset to a reachable random layout and execute script, calling on_frame() before each frame's step"""
    while True:
        layout = env.reset(rng)
        plan = script.plan(layout, rng)
        if plan is not None:
            break

    frames = 0
    for _, goal, duration in plan:
        start = env.twin_targets()
        n = max(1, round(duration * FPS))
        for k in range(n):
            a = min(1.0, (k + 1) / (0.7 * n))   # ramp over 70% of the phase, then settle
            env.set_twin_targets(start + a * (goal - start))
            on_frame()
            env.step_frame()
            frames += 1

    for _ in range(round(FINAL_HOLD * FPS)):
        on_frame()
        env.step_frame()
        frames += 1
    ok, info = env.success()
    return ok, info | layout, frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Record scripted hold-and-place demos as a LeRobot dataset.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--repo-id", default="local/xlerobot_sim_hold_place")
    parser.add_argument("--root", default=None, help="dataset folder (default: LeRobot's cache, ~/.cache/huggingface/lerobot/<repo-id>)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="delete an existing dataset folder first")
    parser.add_argument("--view", action="store_true", help="watch in the MuJoCo viewer instead of recording")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.view:
        import mujoco.viewer
        env = HoldPlaceEnv(render=False)
        script = ScriptedHoldPlace(env)
        with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
            def show():
                viewer.sync()
                time.sleep(1.0 / FPS)

            for i in range(args.episodes):
                ok, info, _ = run_episode(env, script, rng, show)
                print(f"episode {i}: {'success' if ok else 'FAIL'}  dist {info['dist'] * 100:.1f} cm")
                if not viewer.is_running():
                    break
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME
    from lerobot.utils.feature_utils import build_dataset_frame

    root = args.root or HF_LEROBOT_HOME / args.repo_id
    if args.overwrite and os.path.exists(root):
        shutil.rmtree(root)
    dataset = LeRobotDataset.create(args.repo_id, fps=FPS, features=env_mod.dataset_features(),
                                    root=root, robot_type=env_mod.ROBOT_TYPE,
                                    use_videos=True, image_writer_threads=4)
    env = HoldPlaceEnv(render=True)
    script = ScriptedHoldPlace(env)

    def record():
        obs = env.observation()
        action = dict(zip(env_mod.ARM_KEYS + env_mod.BASE_KEYS, env.action().tolist()))
        frame = {**build_dataset_frame(dataset.features, obs, prefix="observation"),
                 **build_dataset_frame(dataset.features, action, prefix="action"), "task": TASK}
        dataset.add_frame(frame)

    saved = tried = 0
    t0 = time.time()
    while saved < args.episodes:
        tried += 1
        ok, info, frames = run_episode(env, script, rng, record)

        if ok:
            dataset.save_episode()
            saved += 1
        else:
            dataset.clear_episode_buffer()

        print(f"episode {saved}/{args.episodes} ({'saved' if ok else 'discarded'}): {frames} frames, "
              f"box {info['dist'] * 100:.1f} cm from target, tilt {info['tilt']:.1f} deg  [{time.time() - t0:.0f} s]")

    dataset.finalize()
    print(f"saved {saved} episodes ({tried} tried) to {root}")


if __name__ == "__main__":
    main()
