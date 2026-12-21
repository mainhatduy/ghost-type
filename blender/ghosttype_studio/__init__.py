"""Blender front end. Use JSON requests so bpy never needs the project's Python packages."""

import json
import os
import subprocess
import uuid
from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from .scene import FINGERS, bake, load

bl_info = {
    "name": "GhostType Studio",
    "author": "GhostType",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > GhostType",
    "category": "Animation",
}


class GTPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    project: StringProperty(name="GhostType repository", subtype="DIR_PATH")

    def draw(self, context):
        self.layout.prop(self, "project")


def root_path(context):
    addon = context.preferences.addons.get(__package__)
    repo = addon.preferences.project if addon else ""
    return Path(repo).expanduser().resolve() if repo else Path(__file__).resolve().parents[2]


def toggle(self, context):
    if (
        context.area
        and context.area.type == "VIEW_3D"
        and self.id_data.camera
        and self.id_data.camera.get("gt_demo")
    ):
        region = context.space_data.region_3d
        if self.show:
            region.view_perspective = "ORTHO"
            region.view_rotation = (1, 0, 0, 0)
            region.view_distance = 0.50
            region.view_location = (0.20, -0.045, 0.04)
        else:
            region.view_perspective = "CAMERA"
    for col in self.id_data.collection.children:
        if col.get("gt_owned"):
            for child in col.children:
                if child.get("gt_owned"):
                    child.hide_viewport = child.hide_render = not self.show


class GTSettings(bpy.types.PropertyGroup):
    text: StringProperty(name="Prompt", default="hello", maxlen=300)
    style: EnumProperty(
        name="Style", items=[(f"{i}-finger", f"{i} fingers", "") for i in (10, 8, 6, 4, 2)]
    )
    motion: EnumProperty(
        name="Motion",
        items=[
            ("synthetic", "Procedural", "Original synthetic engine"),
            ("221357", "Mocap 221357", "How We Type · CC BY-NC 4.0"),
            ("915322", "Mocap 915322", "How We Type · CC BY-NC 4.0"),
        ],
    )
    seed: IntProperty(name="Seed", default=17, min=0)
    wpm: FloatProperty(name="WPM", min=10, max=200, default=55)
    blend: FloatProperty(
        name="Flexion", min=0, max=1, default=0.55, description="0 surface, 1 full finger curl"
    )
    shift: FloatProperty(name="Drift (m)", min=-0.2, max=0.2, default=0.02)
    typos: FloatProperty(name="Error rate", min=0, max=1, default=0)
    angle: FloatProperty(name="Elevation (°)", min=10, max=90, default=48)
    azimuth: FloatProperty(name="Azimuth (°)", min=-90, max=90, default=0)
    noise: FloatProperty(name="XY noise", min=0, max=0.03, default=0.002, precision=4)
    depth: FloatProperty(name="Z noise", min=0, max=0.05, default=0.004, precision=4)
    dropout: FloatProperty(name="Hand dropout", min=0, max=1, default=0.005, precision=4)
    show: BoolProperty(name="Camera comparison", default=False, update=toggle)
    index: IntProperty(name="Event", min=1, default=1)
    finger: EnumProperty(name="Finger", items=[(str(i), s, "") for i, s in enumerate(FINGERS)])
    press: IntProperty(name="Press frame", min=1, default=16)
    path: StringProperty(name="Episode JSON", subtype="FILE_PATH")


def select_event(scene, i):
    s = scene.ghosttype
    events = json.loads(scene["gt_metadata"])["key_events"]
    if not 0 <= i < len(events):
        raise ValueError("Event outside current episode")
    e = events[i]
    s.index = i + 1
    s.finger = str(e["finger_id"])
    s.press = e["frame_press"] + 1
    scene.frame_set(e["frame_peak"] + 1)


def sync(scene, meta):
    s = scene.ghosttype
    recipe = meta["recipe"]
    person = recipe["persona"]
    s.text = recipe["text"]
    s.motion = recipe.get("motion", "synthetic")
    s.style = person["style_bucket"]
    s.seed = recipe["seed"] if recipe["seed"] < 2**31 else 0
    s.wpm = person["wpm"]
    s.blend = recipe["blend"]
    s.shift = recipe["shift"]
    s.typos = person["typo_prob"]
    for prop, key in CAMERA.items():
        setattr(s, prop, recipe["camera"][key])
    if meta["key_events"]:
        select_event(scene, 0)


CAMERA = {
    "angle": "elevation_deg",
    "azimuth": "azimuth_deg",
    "noise": "sigma_xy",
    "depth": "sigma_z",
    "dropout": "frame_dropout_prob",
}


def request(scene, edit=False):
    s = scene.ghosttype
    cam = {key: getattr(s, name) for name, key in CAMERA.items()}
    if "gt_metadata" not in scene:
        return dict(
            text=s.text,
            style=s.style,
            motion=None if s.motion == "synthetic" else s.motion,
            seed=s.seed,
            wpm=s.wpm,
            blend=s.blend,
            shift=s.shift,
            typos=s.typos,
            camera=cam,
        )
    meta = json.loads(scene["gt_metadata"])
    r = meta["recipe"]
    person = r["persona"]
    oldseed = r["seed"] if r["seed"] < 2**31 else 0
    if edit:
        i = s.index - 1
        e = meta["key_events"][i]
        override = r["edits"].setdefault(str(i), {})
        override["finger_id"] = int(s.finger)
        if s.press != e["frame_press"] + 1:
            override["frame_press"] = s.press - 1
        return {"recipe": r}
    if (
        oldseed != s.seed
        or s.style != person["style_bucket"]
        or s.motion != r.get("motion", "synthetic")
    ):
        return dict(
            text=s.text,
            style=s.style,
            motion=None if s.motion == "synthetic" else s.motion,
            seed=s.seed,
            wpm=s.wpm,
            blend=s.blend,
            shift=s.shift,
            typos=s.typos,
            camera=cam,
        )
    # Preserve exact saved doubles unless a UI float was actually edited.
    if (
        s.text != r["text"]
        or abs(person["typo_prob"] - s.typos) > 1e-6
        or abs(person["wpm"] - s.wpm) > 1e-5
    ):
        r["edits"] = {}
    r["text"] = s.text
    for settings, updates in (
        (r, dict(blend=s.blend, shift=s.shift)),
        (person, dict(wpm=s.wpm, typo_prob=s.typos)),
        (r["camera"], cam),
    ):
        for k, v in updates.items():
            if abs(settings[k] - v) > 1e-5:
                settings[k] = v
    return {"recipe": r}


def generate(root, config):
    python = root / ".venv/bin/python"
    if not python.is_file():
        raise ValueError("Set the project folder in add-on preferences and run uv sync")
    job = root / "outputs/studio" / uuid.uuid4().hex
    job.mkdir(parents=True)
    path = job / "request.json"
    path.write_text(json.dumps(config, indent=2))
    env = {
        k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV")
    }
    # Serialize jobs on the calling operator. No stale result can replace a later edit.
    result = subprocess.run(
        [str(python), "-m", "research.sim_v1", "sample", str(job), "--config", str(path)],
        env=env,
        cwd=root,
        capture_output=True,
        text=True,
        timeout=90,
    )
    if result.returncode:
        (job / "error.log").write_text(result.stderr)
        raise ValueError(result.stderr.strip().splitlines()[-1] if result.stderr else "Core failed")
    return Path(result.stdout.strip().splitlines()[-1])


class GTAction(bpy.types.Operator):
    bl_idname = "ghosttype.action"
    bl_label = "GhostType"
    bl_options = {"REGISTER", "UNDO"}
    mode: StringProperty()

    def execute(self, context):
        scene = context.scene
        s = scene.ghosttype
        try:
            if self.mode in ("select", "nearest"):
                i = s.index - 1
                if self.mode == "nearest":
                    events = json.loads(scene["gt_metadata"])["key_events"]
                    i = min(
                        range(len(events)),
                        key=lambda j: abs(events[j]["frame_peak"] + 1 - scene.frame_current),
                    )
                select_event(scene, i)
                return {"FINISHED"}
            if self.mode == "load":
                path = Path(bpy.path.abspath(s.path))
            else:
                config = request(scene, self.mode == "edit")
                if self.mode == "reset":
                    config["recipe"]["edits"] = {}
                path = generate(root_path(context), config)
            meta, arrays = load(path)
            index = s.index - 1
            bake(scene, meta, arrays, s.show)
            sync(scene, meta)
            if self.mode == "edit":
                select_event(scene, index)
            s.path = str(path)
            self.report({"INFO"}, f"GhostType · {path}")
            return {"FINISHED"}
        except (
            ValueError,
            KeyError,
            OSError,
            IndexError,
            RuntimeError,
            subprocess.TimeoutExpired,
        ) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}


class GTPanel(bpy.types.Panel):
    bl_label = "GhostType Studio"
    bl_idname = "GT_PT_studio"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "GhostType"

    def draw(self, context):
        scene = context.scene
        s = scene.ghosttype
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(s, "text")
        box = layout.box()
        box.label(text="Motion  /  60 FPS", icon="ARMATURE_DATA")
        layout.prop(s, "motion")
        if s.motion != "synthetic":
            layout.label(text="How We Type · CC BY-NC 4.0", icon="INFO")
        for k in ("style", "seed", "wpm", "blend", "shift", "typos"):
            box.prop(s, k)
        box = layout.box()
        box.label(text="Webcam", icon="CAMERA_DATA")
        for k in CAMERA:
            box.prop(s, k)
        box.prop(s, "show")
        if s.show:
            box.label(text="Blue reference · Gold observed")
        row = layout.row()
        row.scale_y = 1.35
        row.operator("ghosttype.action", text="Generate & export", icon="PLAY").mode = "generate"
        if "gt_metadata" in scene:
            meta = json.loads(scene["gt_metadata"])
            events = meta["key_events"]
            box = layout.box()
            box.label(text=f"{len(events)} strokes   /   {meta['num_frames']} frames")
            if events:
                current = [
                    e["token"]
                    for e in events
                    if e["frame_press"] < scene.frame_current <= e["frame_release"] + 1
                ]
                box.label(text="Active   " + (" + ".join(current) or "—"))
                box.prop(s, "index")
                row = box.row(align=True)
                row.operator("ghosttype.action", text="Go to event").mode = "select"
                row.operator("ghosttype.action", text="Pick nearest").mode = "nearest"
                if s.index <= len(events):
                    box.label(text=f"Key   {events[s.index - 1]['token']}")
                    box.prop(s, "finger")
                    box.prop(s, "press")
                    box.operator("ghosttype.action", text="Apply event & export").mode = "edit"
                box.operator("ghosttype.action", text="Clear overrides").mode = "reset"
        layout.prop(s, "path")
        layout.operator(
            "ghosttype.action", text="Load saved episode", icon="FILE_FOLDER"
        ).mode = "load"


CLASSES = (GTPreferences, GTSettings, GTAction, GTPanel)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.ghosttype = PointerProperty(type=GTSettings)


def unregister():
    del bpy.types.Scene.ghosttype
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
