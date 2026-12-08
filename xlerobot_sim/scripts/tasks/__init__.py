"""Tasks for twin: one module per task, picked by name.
    (--task <name> in build_scene.py, record_scripted.py, eval_policy.py;
    TASK_NAME=<name> for training/record_real.sh)

Each task module defines:
    NAME, INSTRUCTION          task name and language instruction (real demos carry same text)
    SCENE                      its scene file, mjcf/scene_<NAME>.xml, built by build_scene.py
    objects_xml()              task's objects, added to mjcf/scene_base.xml
    Env(TwinEnv)               reset(rng) -> layout dict, success() -> (ok, info)
    Script (optional)          plan(layout, rng) -> waypoints, for scripted demos

Add a task: write tasks/<name>.py with those, add <name> to NAMES, run build_scene.py --task <name>
"""

import importlib

NAMES = ("bucket_tray", "bucket_tray_v9", "bucket_smalltray")   # v9: handle, logos, 43 g; small tray
ALIASES = {"bucket": "bucket_tray"}   # earlier name, still used by older run scripts


def load(name: str):
    """Task module by name."""
    name = ALIASES.get(name, name)
    if name not in NAMES:
        raise SystemExit(f"unknown task '{name}' (tasks: {', '.join(NAMES)})")
    return importlib.import_module(f"tasks.{name}")
