"""Blender integration test. Run with --factory-startup --background --python-exit-code 1."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ghosttype_studio as studio
from ghosttype_studio.scene import load

if not bpy.app.background:
    raise RuntimeError("Run in background mode")
studio.register()
scene = bpy.context.scene
s = scene.ghosttype
cube = scene.objects["Cube"]


def action(mode):
    assert bpy.ops.ghosttype.action(mode=mode) == {"FINISHED"}


def check():
    meta, a = load(s.path)
    assert meta["text"] == "hello"
    assert scene.frame_end == len(a["world_xyz_m"])
    assert scene.render.fps == 60 and scene.render.fps_base == 1
    assert len(scene.timeline_markers) == 5
    assert scene.objects["Cube"] == cube
    joints = [o for o in scene.objects if "gt_joint" in o]
    assert len(joints) == 42
    for frame in [scene.frame_end, 1, *(e["frame_peak"] + 1 for e in meta["key_events"]), 3]:
        scene.frame_set(frame)
        for o in joints:
            h, i = divmod(o["gt_joint"], 21)
            np.testing.assert_allclose(o.location, a["world_xyz_m"][frame - 1, h, i], atol=1e-6)
    return meta, a


action("generate")
original, arrays = check()
s.show = True
comparison = next(c for c in scene.collection.children if c.get("gt_owned")).children[0]
assert not comparison.hide_viewport
s.show = False
assert comparison.hide_viewport
s.index = 4
action("select")
assert scene.frame_current == original["key_events"][3]["frame_peak"] + 1
s.finger = "7"
action("edit")
edited, before = check()
assert edited["key_events"][2] == original["key_events"][2]
assert edited["key_events"][3]["finger_id"] == 7
scene.frame_set(edited["key_events"][3]["frame_peak"] + 1)
action("nearest")
assert s.index == 4
action("load")
reloaded, _ = check()
assert reloaded == edited
s.noise = 0.012
action("generate")
camera, after = check()
assert camera["key_events"] == edited["key_events"]
np.testing.assert_array_equal(after["world_xyz_m"], before["world_xyz_m"])
s.index = 4
action("select")
s.press = 1
old = scene["gt_metadata"]
try:
    bpy.ops.ghosttype.action(mode="edit")
except RuntimeError as exc:
    assert "first feasible" in str(exc)
else:
    raise AssertionError("Invalid edit not rejected")
assert scene["gt_metadata"] == old
action("reset")
reset, reset_data = check()
assert reset["key_events"] == original["key_events"]
np.testing.assert_array_equal(reset_data["world_xyz_m"], arrays["world_xyz_m"])
if (Path(__file__).resolve().parents[1] / "outputs/reference/221357.npz").exists():
    s.motion = "221357"
    action("generate")
    mocap, captured = check()
    assert mocap["split"] == "research"
    assert mocap["recipe"]["motion"] == "221357"
    s.index = 4
    action("select")
    s.finger = "7"
    action("edit")
    edited, _ = check()
    assert edited["key_events"][3]["finger_id"] == 7
    action("reset")
    _, restored = check()
    np.testing.assert_array_equal(restored["world_xyz_m"], captured["world_xyz_m"])
    s.text = "two hands"
    action("generate")
    m, _ = load(s.path)
    assert m["text"] == s.text and len(m["key_events"]) == 9
    print("PASS: mocap controls, finger edit, deterministic replay and new phrase")
studio.unregister()
print("PASS: 42 joint tracks, event picking, edits, reload, comparison, failure recovery, reset")
