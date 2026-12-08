"""Where the twin's scripts find the platform packages they read, in a source checkout or an installed workspace.

    package_dir("xlerobot_description")   # urdf/, meshes/
    package_dir("xlerobot_hardware")      # config/twin_bridge.yaml (joint map)

Order: <NAME>_DIR environment variable (e.g. XLEROBOT_DESCRIPTION_DIR), then the workspace around this package
(siblings, then other repositories' folders next to this one: */<name>, */src/<name>), then the ament index
    (ROS sourced).
ensure_meshes_link(): MJCF files load ../meshes; links this package's meshes/ to xlerobot_description's when missing.
"""
from functools import cache
import os
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]


@cache
def package_dir(name: str) -> Path:
    """Folder of a ROS package (source or installed share) that has package.xml."""
    env = os.environ.get(f"{name.upper()}_DIR")
    if env:
        return Path(env)
    for root in (PKG.parent, PKG.parent.parent, PKG.parent.parent.parent):
        for candidate in (root / name, *sorted(root.glob(f"*/{name}")), *sorted(root.glob(f"*/src/{name}"))):
            if (candidate / "package.xml").is_file():
                return candidate
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory(name))
    except (ImportError, LookupError):
        pass
    raise FileNotFoundError(f"{name} not found: check it out in the same workspace, source ROS, "
                            f"or set {name.upper()}_DIR")


def ensure_meshes_link() -> None:
    """Make meshes/ (git-ignored) point to xlerobot_description's meshes, if it doesn't resolve already."""
    link = PKG / "meshes"
    if link.exists():
        return
    if link.is_symlink():
        link.unlink()   # dangling: description moved
    link.symlink_to(os.path.relpath(package_dir("xlerobot_description") / "meshes", PKG))
