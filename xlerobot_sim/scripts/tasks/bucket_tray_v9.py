"""Bucket into tray, twin v9:
    bucket with hinged wire handle,
    logos and measured 43 g (tasks/bucket_tray.py, V9_LARGE); large blue art tray as in v8.
    For re-evaluating v8-trained policies on more detailed bucket
"""
import twin
from tasks import bucket_tray as v8

NAME = "bucket_tray_v9"
SCENE = twin.PKG / "mjcf" / f"scene_{NAME}.xml"
INSTRUCTION = v8.INSTRUCTION
SPEC = v8.V9_LARGE


def objects_xml() -> str:
    return v8.objects_xml(SPEC)


class Env(v8.BucketTrayEnv):
    scene, spec = SCENE, SPEC


Script = v8.ScriptedBucketTray
