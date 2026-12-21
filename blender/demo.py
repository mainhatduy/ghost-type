"""Build a standalone, portable demonstration in a fresh background Blender process."""

import sys
from pathlib import Path

import bpy
import mathutils

sys.path.insert(0, str(Path(__file__).parent))
import ghosttype_studio as studio
from ghosttype_studio.scene import bake, load, material

if not bpy.app.background:
    raise RuntimeError("Use blender --background --factory-startup")
args = sys.argv[sys.argv.index("--") + 1 :]
sample, out = (Path(x).resolve() for x in args[:2])
comparison = "--compare" in args[2:]
out.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
meta, data = load(sample)
studio.register()
scene.world = bpy.data.worlds.new("Midnight")
scene.world.color = (0.12, 0.15, 0.22)
scene.render.engine = "CYCLES"
scene.cycles.samples = 8
scene.cycles.use_denoising = True
scene.render.resolution_x = 1280
scene.render.resolution_y = 800
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - Medium High Contrast"
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(out / "preview.png")
bpy.ops.object.camera_add(location=(0, -0.155, 0.67))
cam = bpy.context.object
cam.rotation_euler = (
    (mathutils.Vector((0, -0.045, 0.02)) - cam.location).to_track_quat("-Z", "Y").to_euler()
)
cam.data.type = "ORTHO"
cam.data.ortho_scale = 0.45
if meta["recipe"].get("motion"):
    cam.location.y -= 0.031
    cam.location.x += 0.012
cam.data.clip_start = 0.001
scene.camera = cam


def light(x, y, z, power, size):
    bpy.ops.object.light_add(type="AREA", location=(x, y, z))
    lamp = bpy.context.object
    lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()
    lamp.data.energy = power
    lamp.data.size = size


light(-0.28, -0.2, 0.45, 2.2, 0.4)
light(0.26, 0.14, 0.27, 1, 0.22)
light(0, 0.3, 0.28, 1, 0.2)
floor = material("Slate", (0.008, 0.013, 0.029, 1))
grid = material("Grid", (0.026, 0.046, 0.078, 1))
floor.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.97
grid.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.94
ink = material("Letter", (0.52, 0.67, 0.84, 1))
bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, -0.061))
bpy.context.object.data.materials.append(floor)
for axis in (0, 1):
    for i in range(-22, 23) if comparison else range(-16, 17):
        pos = [0, 0, -0.0609]
        pos[axis] = i * 0.025
        bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
        o = bpy.context.object
        o.scale = (0.00026, 1, 0.0001) if axis == 0 else (1.2, 0.00026, 0.0001)
        o.data.materials.append(grid)


def caption(text, x, y, size, mat=ink, align="LEFT"):
    bpy.ops.object.text_add()
    font = bpy.context.object
    font.parent = cam
    font.location = (x, y, -0.19)
    font.data.size = size
    font.data.body = text
    font.data.align_x = align
    font.data.align_y = "CENTER"
    flat = mat.copy()
    nodes = flat.node_tree.nodes
    shader = nodes.new("ShaderNodeEmission")
    shader.inputs[0].default_value = mat.diffuse_color
    shader.inputs[1].default_value = 1.65
    flat.node_tree.links.new(shader.outputs[0], nodes.get("Material Output").inputs[0])
    font.data.materials.append(flat)
    font.visible_shadow = False
    return font


if comparison:
    from comparison import build

    build(scene, cam, caption, out, meta)
else:
    caption("GHOSTTYPE", -0.20, 0.119, 0.013)
    credit = meta["recipe"].get("reference", {}).get("credit")
    if credit:
        bpy.data.texts.new("Motion source and license").write(credit)
    caption(
        "HOW WE TYPE     /     CC BY-NC 4.0" if credit else "MOTION STUDY     /     60 FPS",
        0.20,
        0.119,
        0.008,
        align="RIGHT",
    )
    cam["gt_demo"] = True
    bake(scene, meta, data)
    studio.sync(scene, meta)
    scene.ghosttype.path = str(sample)
    scene.frame_set(
        meta["key_events"][min(2, len(meta["key_events"]) - 1)]["frame_peak"] + 1
        if meta["key_events"]
        else 1
    )
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.shading.color_type = "MATERIAL"
            space.shading.light = "FLAT"
            space.clip_start = 0.001
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 14
bpy.ops.object.select_all(action="DESELECT")
scene.frame_set(scene.frame_current)
scene.render.filepath = "//comparison-blender.png" if comparison else "//preview.png"
scene.render.fps = 60
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(
    filepath=str(out / ("Comparison.blend" if comparison else "GhostType.blend"))
)
bpy.ops.render.render(write_still=True)
