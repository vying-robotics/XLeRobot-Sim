#!/usr/bin/env python3
"""Record scripted demos of a task (tasks/<name>.py) in MuJoCo twin as a LeRobot dataset.

Each episode lays task out at random (the task's Env), then runs the task's Script
    (bucket_tray: grips the bucket wall from both sides, lifts it, carries it into the tray,
    releases it and returns to the rest pose)
Only episodes that succeed are saved.
Dataset has real robot's features (twin.py), so it trains and merges with real recordings.

    # --task bucket_tray (default):
    python scripts/record_scripted.py --episodes 200 --repo-id local/xlerobot_sim_bucket_tray_v8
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
import tasks
import twin
from twin import FPS

FINAL_HOLD = 2.0  # s hold still at end (jaws open, arms at rest), so policy learns to stop instead of re-grasping


def run_episode(env: twin.TwinEnv, script, rng, on_frame) -> tuple[bool, dict, int]:
    """Reset to a reachable random layout and execute script, calling on_frame() before each frame's step."""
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
    parser = argparse.ArgumentParser(description="Record scripted demos of a task as a LeRobot dataset")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--task", default="bucket_tray", help=f"task ({', '.join(tasks.NAMES)})")
    parser.add_argument("--repo-id", default=None, help="default local/xlerobot_sim_<task>")
    parser.add_argument("--root", default=None,
                        help="dataset folder (default: LeRobot's cache, ~/.cache/huggingface/lerobot/<repo-id>)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true", help="delete an existing dataset folder first")
    parser.add_argument("--view", action="store_true", help="watch in the MuJoCo viewer instead of recording")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    task = tasks.load(args.task)
    if not hasattr(task, "Script"):
        raise SystemExit(f"task '{task.NAME}' has no scripted demos")
    args.repo_id = args.repo_id or f"local/xlerobot_sim_{task.NAME}"

    if args.view:
        import mujoco.viewer
        env = task.Env(render=False)
        script = task.Script(env)
        with mujoco.viewer.launch_passive(env.m, env.d) as viewer:
            def show():
                viewer.sync()
                time.sleep(1.0 / FPS)

            for i in range(args.episodes):
                ok, info, _ = run_episode(env, script, rng, show)
                print(f"episode {i}: {'success' if ok else 'FAIL'}  "
                      f"bucket {info['dist'] * 100:.1f} cm from tray center")
                if not viewer.is_running():
                    break
        return

    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.utils.constants import HF_LEROBOT_HOME
    from lerobot.utils.feature_utils import build_dataset_frame

    root = args.root or HF_LEROBOT_HOME / args.repo_id
    if args.overwrite and os.path.exists(root):
        shutil.rmtree(root)
    dataset = LeRobotDataset.create(args.repo_id, fps=FPS, features=twin.dataset_features(),
                                    root=root, robot_type=twin.ROBOT_TYPE,
                                    use_videos=True, image_writer_threads=4)
    env = task.Env(render=True)
    script = task.Script(env)

    def record():
        obs = env.observation()
        action = dict(zip(twin.ARM_KEYS + twin.BASE_KEYS, env.action().tolist()))
        frame = {**build_dataset_frame(dataset.features, obs, prefix="observation"),
                 **build_dataset_frame(dataset.features, action, prefix="action"), "task": task.INSTRUCTION}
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
              f"bucket {info['dist'] * 100:.1f} cm from tray center, tilt {info['tilt']:.1f} deg  "
              f"[{time.time() - t0:.0f} s]")

    dataset.finalize()
    print(f"saved {saved} episodes ({tried} tried) to {root}")


if __name__ == "__main__":
    main()
