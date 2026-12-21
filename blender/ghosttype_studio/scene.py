"""Bake ordinary Blender animation. Playback needs neither the add-on nor Python Core."""

import hashlib
import json
from pathlib import Path

import bmesh
import bpy
import numpy as np

COLORS = ((0.06, 0.66, 0.96, 1), (0.98, 0.26, 0.09, 1))
GOLD = (1.0, 0.74, 0.06, 1)
FINGERS = (
    "L pinky",
    "L ring",
    "L middle",
    "L index",
    "L thumb",
    "R thumb",
    "R index",
    "R middle",
    "R ring",
    "R pinky",
)


def load(path):
    path = Path(path)
    meta = json.loads(path.read_text())
    if meta.get("schema") != 2:
        raise ValueError("Expected v2. Legacy files have ambiguous coordinates.")
    npz = path.with_suffix(".npz")
    if hashlib.sha256(npz.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Incomplete episode")
    with np.load(npz, allow_pickle=False) as src:
        arrays = dict(src)
    world = arrays["world_xyz_m"]
    if world.shape != (meta["num_frames"], 2, 21, 3) or not np.isfinite(world).all():
        raise ValueError("Invalid skeleton")
    return meta, arrays


def material(name, color):
    mat = bpy.data.materials.new("GT · " + name)
    mat.diffuse_color = color
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Metallic"].default_value = 0.23
    bsdf.inputs["Roughness"].default_value = 0.32
    bsdf.inputs["Emission Color"].default_value = color
    bsdf.inputs["Emission Strength"].default_value = 0.15
    return mat


def shape(name, mat, radius, rod=False):
    mesh = bpy.data.meshes.new("GT · " + name)
    bm = bmesh.new()
    if rod:
        bmesh.ops.create_cone(
            bm, cap_ends=True, segments=16, radius1=radius, radius2=radius, depth=1
        )
        for v in bm.verts:
            x, y, z = v.co
            v.co = (x, z + 0.5, -y)
    else:
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    for face in mesh.polygons:
        face.use_smooth = True
    return mesh


def obj(collection, name, mesh):
    item = bpy.data.objects.new(name, mesh)
    item["gt_owned"] = True
    collection.objects.link(item)
    return item


def track(item, field, values):
    # A fresh action per object allows scrubbing and saving without Python callbacks.
    action = bpy.data.actions.new(item.name)
    slot = action.slots.new("OBJECT", item.name)
    strip = action.layers.new("GhostType").strips.new(type="KEYFRAME")
    bag = strip.channelbag(slot, ensure=True)
    frames = np.arange(1, len(values) + 1, dtype=np.float32)
    for axis, coords in enumerate(values.T):
        curve = bag.fcurves.new(data_path=field, index=axis)
        curve.keyframe_points.add(len(values))
        curve.keyframe_points.foreach_set("co", np.column_stack((frames, coords)).ravel())
        curve.update()
    anim = item.animation_data_create()
    anim.action = action
    anim.action_slot = slot


def rod(col, name, mesh, start, end):
    link = obj(col, name, mesh)
    link.constraints.new("COPY_LOCATION").target = start
    stretch = link.constraints.new("STRETCH_TO")
    stretch.target = end
    stretch.rest_length = 1
    stretch.volume = "NO_VOLUME"
    return link


def hands(col, meta, data):
    accent = material("Stroke", GOLD)
    hit = shape("Pulse", accent, 0.007)
    world = data["world_xyz_m"]
    for h, side in enumerate("LR"):
        mat = material(side, COLORS[h])
        joint = shape(side + " joint", mat, 0.0037)
        tip = shape(side + " tip", mat, 0.0047)
        wrist = shape(side + " wrist", mat, 0.006)
        edge = shape(side + " link", mat, 0.00185, True)
        points = []
        for i in range(21):
            mesh = wrist if i == 0 else tip if i in meta["tips"] else joint
            point = obj(col, f"GT {side} {i:02d}", mesh)
            point["gt_joint"] = 21 * h + i
            track(point, "location", world[:, h, i])
            points.append(point)
        for a, b in ((5, 9), (9, 13), (13, 17), (1, 5)):
            rod(col, f"GT {side} arch {a}-{b}", edge, points[a], points[b])
        for a, b in meta["edges"]:
            rod(col, f"GT {side} {a}-{b}", edge, points[a], points[b])
        for d, i in enumerate(meta["tips"]):
            f = 4 - d if h == 0 else 5 + d
            key = obj(col, "GT " + FINGERS[f], hit)
            key.constraints.new("COPY_LOCATION").target = points[i]
            visible = np.zeros((len(world), 3), np.float32)
            for ev in meta["key_events"]:
                if ev["finger_id"] == f:
                    visible[ev["frame_press"] : ev["frame_release"] + 1] = 1
            track(key, "scale", visible)


def observation(col, meta, data):
    """Overlay normalized detections on the ideal projection on a separate image plane."""
    if meta["coordinates"] != "image_xy_wrist_z":
        return
    camera = meta["recipe"]["camera"]
    scale = np.array([0.40, -0.40 * camera["height"] / camera["width"]])
    origin = np.array([0.25, 0.065])
    for key, mat, radius in (
        ("ideal_xy", material("Reference", (0.45, 0.65, 0.8, 1)), 0.0025),
        ("landmarks", material("Observation", GOLD), 0.0016),
    ):
        mesh = shape(key, mat, radius)
        for h in range(2):
            for i in range(21):
                point = obj(col, f"Camera {key} {h} {i}", mesh)
                coords = data[key][:, h, i, :2]
                valid = np.isfinite(coords).all(axis=-1)
                if key == "landmarks":
                    valid &= data["hand_present"][:, h]
                xyz = np.zeros((len(coords), 3))
                xyz[:, :2] = np.nan_to_num(coords) * scale + origin
                xyz[:, 2] = 0.006 if key == "landmarks" else 0
                track(point, "location", xyz)
                track(point, "scale", np.repeat(valid[:, None], 3, axis=1).astype(float))


def cleanup(col):
    for child in list(col.children):
        if child.get("gt_owned"):
            cleanup(child)
    for item in list(col.objects):
        if not item.get("gt_owned") or len(item.users_collection) > 1:
            continue
        mesh = item.data
        action = item.animation_data.action if item.animation_data else None
        bpy.data.objects.remove(item, do_unlink=True)
        if action and not action.users:
            bpy.data.actions.remove(action)
        if mesh and mesh.users == 0:
            mats = list(mesh.materials)
            if isinstance(mesh, bpy.types.Curve):
                bpy.data.curves.remove(mesh)
            else:
                bpy.data.meshes.remove(mesh)
            for mat in mats:
                if mat and mat.users == 0:
                    bpy.data.materials.remove(mat)
    if not col.objects and not col.children:
        bpy.data.collections.remove(col)
    else:
        col.pop("gt_owned", None)


def captions(cam, col, meta):
    def label(text, x, y, size, color, align="CENTER"):
        curve = bpy.data.curves.new("GT Caption", "FONT")
        curve.body = text
        curve.align_x = align
        curve.align_y = "CENTER"
        curve.size = size
        item = obj(col, "GT Caption", curve)
        item.parent = cam
        item.location = (x, y, -0.19)
        item.visible_shadow = False
        mat = material("Text", color)
        nodes = mat.node_tree.nodes
        shader = nodes.new("ShaderNodeEmission")
        shader.inputs[0].default_value = color
        shader.inputs[1].default_value = 1.65
        mat.node_tree.links.new(shader.outputs[0], nodes.get("Material Output").inputs[0])
        curve.materials.append(mat)
        return item

    label("L   /   LEFT", -0.2, -0.114, 0.008, COLORS[0], "LEFT")
    label("R   /   RIGHT", 0.2, -0.114, 0.008, COLORS[1], "RIGHT")
    events = meta["key_events"]
    ink = (0.52, 0.67, 0.84, 1)
    if len(events) > 20 or not events:
        label(f"{len(events)} STROKES" if events else "IDLE", 0, -0.114, 0.01, ink)
        return
    width = min(0.02, 0.26 / len(events))
    for i, e in enumerate(events):
        x = (i - (len(events) - 1) / 2) * width
        label(
            {"space": "_", "backspace": "<"}.get(e["token"], e["token"]),
            x,
            -0.114,
            0.9 * width,
            ink,
        )
        dot = label("•", x, -0.127, 0.012, GOLD)
        for f, v in [
            (e["frame_press"], 0),
            (e["frame_press"] + 1, 1),
            (e["frame_release"] + 1, 1),
            (e["frame_release"] + 2, 0),
        ]:
            dot.scale = (v, v, v)
            dot.keyframe_insert("scale", frame=f)


def bake(scene, meta, data, show=False):
    old = [c for c in scene.collection.children if c.get("gt_owned")]
    col = bpy.data.collections.new("GhostType • 60 FPS")
    col["gt_owned"] = True
    scene.collection.children.link(col)
    try:
        hands(col, meta, data)
        if scene.camera and scene.camera.get("gt_demo"):
            captions(scene.camera, col, meta)
        obs = bpy.data.collections.new("GT • Camera comparison")
        obs["gt_owned"] = True
        col.children.link(obs)
        observation(obs, meta, data)
        obs.hide_viewport = obs.hide_render = not show
    except Exception:
        cleanup(col)
        raise
    for c in old:
        cleanup(c)
    for marker in list(scene.timeline_markers):
        if marker.name.startswith("GT | "):
            scene.timeline_markers.remove(marker)
    for e in meta["key_events"]:
        label = f"GT | {e['event_id'] + 1} {e['token']} · {FINGERS[e['finger_id']]}"
        scene.timeline_markers.new(label, frame=e["frame_peak"] + 1)
    scene.frame_start = 1
    scene.frame_end = meta["num_frames"]
    scene.render.fps = 60
    scene.render.fps_base = 1
    scene["gt_metadata"] = json.dumps(meta)
    scene.frame_set(1)
    return col
