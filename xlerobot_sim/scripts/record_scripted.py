#!/usr/bin/env python3
"""Record scripted two-handed hold-and-place demos in the MuJoCo twin as a LeRobot dataset

Each episode places the tray and a green target pad at random,
    then the script pinches both end walls of the tray, lifts it, carries it onto the pad,
    sets it down and releases it. 

Only episodes that succeed are saved.
The dataset has the real robot's features (hold_place_env.py),
    so it trains and mixes like real recordings.

    python scripts/record_scripted.py --episodes 50 --repo-id local/xlerobot_sim_hold_place
    python scripts/record_scripted.py --view        # watch scripted episodes, nothing recorded
"""

import argparse
import os
import shutil
import sys
import time

if "--view" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering

import numpy as np

import hold_bucket_env
import hold_place_env as env_mod
from hold_place_env import FPS, HoldPlaceEnv
from scripted_lift import CLEAR_GAP, JAW_CLOSED, JAW_OPEN, LIFT, TIP_ABOVE_TABLE, TIP_WALL_GAP, TwinArms, tray_grasp

# Phase durations (s), each scaled by a random factor per episode
PHASES = (("above", 2.0), ("lower", 1.2),  # above: unfold from the rest pose to over the end walls
          ("close", 0.8), ("lift", 1.2),
          ("carry", 1.6), ("place", 1.2),
          ("release", 1.0), ("clear", 0.6), ("retract", 1.0))
DURATION_JITTER = 0.15
FINAL_HOLD = 2.0  # s hold still at the end (jaws open, arms retracted), so policy learns to stop instead of re-grasping


class ScriptedHoldPlace:
    """Plans an episode's joint-space waypoints from tray and target layout"""

    def __init__(self, env: HoldPlaceEnv):
        self.env = env
        self.arms = TwinArms(env.m)

    def plan(self, layout: dict, rng: np.random.Generator) -> list[tuple[str, np.ndarray, float]] | None:
        """[(phase, 12 twin joint targets, duration)], or None if a waypoint is out of reach."""
        tx_, ty_, yaw = layout["tray"]
        tray, target = np.array([tx_, ty_]), np.array(layout["target"])

        low = self.env.table_top + TIP_ABOVE_TABLE
        high = low + LIFT

        where = {"above": (tray, high, JAW_OPEN), "lower": (tray, low, JAW_OPEN),
                 "close": (tray, low, JAW_CLOSED), "lift": (tray, high, JAW_CLOSED),
                 "carry": (target, high, JAW_CLOSED), "place": (target, low, JAW_CLOSED),
                 "release": (target, low, JAW_OPEN), "clear": (target, low, JAW_OPEN), "retract": (target, high, JAW_OPEN)}

        self.arms.ik.qpos[:] = self.env.d.qpos
        q = {c: self.env.d.ctrl[self.arms.acts[c][:5]].copy() for c in "LR"}
        plan = []
        for name, duration in PHASES:
            center, z, jaw = where[name]
            gap = CLEAR_GAP if name in ("clear", "retract") else TIP_WALL_GAP
            grasp = tray_grasp(self.env.m, center, yaw, z, gap)  # tray keeps yaw while carried
            twin = np.zeros(12)

            for k, chain in enumerate("LR"):
                tip, open_dir, finger_dir = grasp[chain]
                q[chain], err = self.arms.solve(chain, tip, q[chain], open_dir=open_dir, finger_dir=finger_dir)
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


TASKS = {"tray": (HoldPlaceEnv, ScriptedHoldPlace, env_mod.TASK),
         "bucket": (hold_bucket_env.HoldBucketEnv, hold_bucket_env.ScriptedHoldBucket, hold_bucket_env.TASK)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Record scripted hold-and-place demos as a LeRobot dataset.")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--repo-id", default="local/xlerobot_sim_hold_place")
    parser.add_argument("--root", default=None, help="dataset folder (default: LeRobot's cache, ~/.cache/huggingface/lerobot/<repo-id>)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="delete an existing dataset folder first")
    parser.add_argument("--view", action="store_true", help="watch in the MuJoCo viewer instead of recording")
    parser.add_argument("--task", choices=sorted(TASKS), default="bucket", help="bucket into tray (v8) or tray onto pad (v1-v7)")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    Env, Script, task_text = TASKS[args.task]

    if args.view:
        import mujoco.viewer
        env = Env(render=False)
        script = Script(env)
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
    env = Env(render=True)
    script = Script(env)

    def record():
        obs = env.observation()
        action = dict(zip(env_mod.ARM_KEYS + env_mod.BASE_KEYS, env.action().tolist()))
        frame = {**build_dataset_frame(dataset.features, obs, prefix="observation"),
                 **build_dataset_frame(dataset.features, action, prefix="action"), "task": task_text}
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
              f"object {info['dist'] * 100:.1f} cm from target, tilt {info['tilt']:.1f} deg  [{time.time() - t0:.0f} s]")

    dataset.finalize()
    print(f"saved {saved} episodes ({tried} tried) to {root}")


if __name__ == "__main__":
    main()
