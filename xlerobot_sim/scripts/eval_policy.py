#!/usr/bin/env python3
r"""Evaluate a trained LeRobot policy on a task (tasks/<name>.py) in MuJoCo twin.

Runs new random layouts (a different seed range from record_scripted.py),
    feeds policy the same observations a real recording has (twin.py),
    and reports success rate.

The policy runs as LeRobot runs it on a real robot:
    build_inference_frame -> preprocessor -> select_action -> postprocessor -> make_robot_action

    python scripts/eval_policy.py --policy <run>/checkpoints/last/pretrained_model --episodes 20
    python scripts/eval_policy.py --policy <...> --episodes 3 --view
    python scripts/eval_policy.py --policy <...> --episodes 5 --video <folder>   # MP4 per episode
    python scripts/eval_policy.py --policy <...> --temporal-ensemble 0.01        # ACT: blend overlapping chunks
    python scripts/eval_policy.py --policy <...> --n-action-steps 10             # re-predict every 10 frames
    python scripts/eval_policy.py --policy <...> \
        --rename-map '{"observation.images.head": "observation.images.camera1", ...}'
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

if "--view" not in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np
import tasks
import torch
import twin
from twin import FPS


def load_policy(path: str, device: str, temporal_ensemble: float | None = None, n_action_steps: int | None = None,
                rename_map: dict[str, str] | None = None):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    config = PreTrainedConfig.from_pretrained(path)
    if temporal_ensemble is not None:
        # ACT: predict a chunk every frame and blend overlapping predictions (weights exp(-coeff * i))
        if not hasattr(config, "temporal_ensemble_coeff"):
            raise ValueError(f"{config.type} policies have no temporal ensembling")
        config.temporal_ensemble_coeff, config.n_action_steps = temporal_ensemble, 1

    if n_action_steps is not None:
        # Actions run from each predicted chunk before predicting again (checkpoint default: whole chunk)
        if not hasattr(config, "n_action_steps"):
            raise ValueError(f"{config.type} policies have no n_action_steps")
        if temporal_ensemble is not None and n_action_steps != 1:
            raise ValueError("temporal ensembling needs n_action_steps 1")
        chunk = getattr(config, "chunk_size", n_action_steps)
        if not 1 <= n_action_steps <= chunk:
            raise ValueError(f"n_action_steps must be between 1 and the chunk size ({chunk})")
        config.n_action_steps = n_action_steps

    policy = get_policy_class(config.type).from_pretrained(path, config=config)
    policy.to(device).eval()
    overrides = {"device_processor": {"device": device}}

    if rename_map:  # same camera renaming the policy was trained with (e.g. SmolVLA's camera1..3)
        overrides["rename_observations_processor"] = {"rename_map": rename_map}
    pre, post = make_pre_post_processors(policy.config, pretrained_path=path, preprocessor_overrides=overrides)
    return policy, pre, post


class EpisodeVideo:
    """H.264 MP4 of what policy sees: head camera, with both wrist cameras stacked on the right."""

    def __init__(self, path: Path):
        import av
        self.path = path
        self.container = av.open(str(path), mode="w")
        self.stream = self.container.add_stream("libx264", rate=FPS)
        self.stream.width, self.stream.height, self.stream.pix_fmt = 960, 480, "yuv420p"

    def add(self, obs: dict) -> None:
        import av
        wrists = np.concatenate([obs["left_wrist"][::2, ::2], obs["right_wrist"][::2, ::2]], axis=0)
        frame = np.ascontiguousarray(np.concatenate([obs["head"], wrists], axis=1))
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def close(self, name: str) -> Path:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()
        return self.path.rename(self.path.with_name(name))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a policy on hold-and-place in the twin.")
    parser.add_argument("--policy", required=True, help="checkpoint's pretrained_model folder")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000, help="layout seed (recording uses 0)")
    parser.add_argument("--seconds", type=float, default=16.0, help="episode length")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--view", action="store_true", help="watch in the MuJoCo viewer")
    parser.add_argument("--task", default="bucket_tray",
                        help=f"task ({', '.join(tasks.NAMES)}; 'bucket' = bucket_tray)")
    parser.add_argument("--video", type=Path, default=None, help="folder for an MP4 per episode")
    parser.add_argument("--temporal-ensemble", type=float, default=None, metavar="COEFF",
                        help="ACT temporal ensembling coefficient (the ACT paper uses 0.01)")
    parser.add_argument("--rename-map", type=json.loads, default=None, metavar="JSON",
                        help="observation renaming used in training (lerobot-train --rename_map)")
    parser.add_argument("--n-action-steps", type=int, default=None, metavar="N",
                        help="actions to run from each predicted chunk before predicting again (default: checkpoint's)")
    args = parser.parse_args()
    if args.video:
        args.video.mkdir(parents=True, exist_ok=True)

    from lerobot.policies.utils import build_inference_frame, make_robot_action

    policy, pre, post = load_policy(args.policy, args.device, args.temporal_ensemble, args.n_action_steps,
                                    args.rename_map)
    features = twin.dataset_features()
    keys = twin.ARM_KEYS + twin.BASE_KEYS
    task = tasks.load(args.task)
    env = task.Env(render=True)
    reachable = task.Script(env) if hasattr(task, "Script") else None
    rng = np.random.default_rng(args.seed)

    viewer = None
    if args.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(env.m, env.d)

    results = []
    t0 = time.time()
    for ep in range(args.episodes):
        while True:  # same layouts the scripted demos can do
            layout = env.reset(rng)
            if reachable is None or reachable.plan(layout, rng) is not None:
                break
        policy.reset()
        video = EpisodeVideo(args.video / f"ep{ep:02d}.mp4") if args.video else None
        for _ in range(round(args.seconds * FPS)):
            obs = env.observation()
            if video is not None:
                video.add(obs)
            batch = build_inference_frame(obs, args.device, features, task=task.INSTRUCTION, robot_type=twin.ROBOT_TYPE)
            with torch.inference_mode():
                action = post(policy.select_action(pre(batch)))
            named = make_robot_action(action, features)
            env.set_action(np.array([named[k] for k in keys]))
            env.step_frame()
            if viewer is not None:
                viewer.sync()
        ok, info = env.success()
        results.append(ok)
        if video is not None:
            video.close(f"ep{ep:02d}_{'success' if ok else 'fail'}.mp4")
        print(f"episode {ep}: {'success' if ok else 'fail   '}  object {info['dist'] * 100:4.1f} cm from target, "
              f"tilt {info['tilt']:4.1f} deg, resting {info['resting']}, released {info['released']}  "
              f"[{time.time() - t0:.0f} s]")
    print(f"success rate: {sum(results)}/{len(results)} = {100 * sum(results) / len(results):.0f}%")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
