"""Build an orbitable three-way review of one captured phrase at shared timestamps."""

import json
from pathlib import Path

import bpy
import numpy as np
from ghosttype_studio.scene import FINGERS, hands


def build(scene, cam, caption, out: Path, meta):
    recording = json.loads((out / "comparison.json").read_text())
    events = recording["events"]
    scene.render.resolution_x = 1800
    scene.render.resolution_y = 700
    cam.data.ortho_scale = 1.04
    cam.location.x = 0
    cam.location.y = -0.15
    scene.frame_start = 1
    scene.render.fps = 60
    bpy.data.texts.new("Source, license and timing").write(json.dumps(recording, indent=2))
    caption("GHOSTTYPE    /    MOTION STUDY", -0.48, 0.178, 0.015)
    caption("HOW WE TYPE     /     CC BY-NC 4.0", 0.48, 0.178, 0.012, align="RIGHT")
    with np.load(out / "comparison.npz") as raw:
        scene.frame_end = len(raw["reference"])
        for key, label, offset in (
            ("old", "Original simulation", -0.33),
            ("reference", "Recorded motion", 0),
            ("new", "Motion matching", 0.33),
        ):
            col = bpy.data.collections.new(label)
            scene.collection.children.link(col)
            pts = raw[key].copy()
            pts[..., 0] += offset
            hands(col, dict(meta, key_events=events), {"world_xyz_m": pts})
            caption(label, offset, 0.14, 0.019, align="CENTER")
    for e in events:
        name = f"{e['event_id'] + 1}   {e['token']}   /   {FINGERS[e['finger_id']]}"
        scene.timeline_markers.new(name, frame=e["frame_peak"] + 1)
    text = "".join(" " if e["token"] == "space" else e["token"] for e in events)
    caption(text, 0, -0.155, 0.022, align="CENTER")
    scene.frame_set(events[3]["frame_peak"] + 1)
