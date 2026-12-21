"""Run with Blender -P blender/launch.py to register for this session only."""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).parent))
import ghosttype_studio

if not hasattr(bpy.types.Scene, "ghosttype"):
    ghosttype_studio.register()
if "gt_metadata" in bpy.context.scene:
    import json

    ghosttype_studio.sync(bpy.context.scene, json.loads(bpy.context.scene["gt_metadata"]))
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.show_region_ui = True
        if bpy.context.scene.camera and bpy.context.scene.camera.get("gt_demo"):
            area.spaces.active.shading.light = "FLAT"
            area.spaces.active.region_3d.view_camera_offset = (0.1, 0)
        if not bpy.app.background:

            def open_panel(area=area):
                region = next(r for r in area.regions if r.type == "UI")
                if hasattr(region, "active_panel_category"):
                    region.active_panel_category = "GhostType"
                    area.tag_redraw()

            bpy.app.timers.register(open_panel, first_interval=0.6)
