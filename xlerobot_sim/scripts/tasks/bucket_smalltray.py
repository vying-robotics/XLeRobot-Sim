"""Bucket into small tray, twin v9:
    v9 bucket (hinged wire handle, logos, 43 g) into small blue tray (24.4 x 18.2 x 2.4 cm outside),
    placed like large tray.
    Real demos: local/xlerobot_bucket_smalltray, same instruction as large tray
"""
import twin
from tasks import bucket_tray as v8

NAME = "bucket_smalltray"
SCENE = twin.PKG / "mjcf" / f"scene_{NAME}.xml"
INSTRUCTION = v8.INSTRUCTION
SPEC = v8.V9_SMALL


def objects_xml() -> str:
    return v8.objects_xml(SPEC)


class Env(v8.BucketTrayEnv):
    scene, spec = SCENE, SPEC


Script = v8.ScriptedBucketTray
