"""Render synchronized orthographic views directly from the three 3D motion arrays."""

import json
import subprocess
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research.sim_v1.hand_model import BONE_EDGES, FINGERTIP_INDICES
from research.sim_v1.persona import finger_to_hand_digit

W, H = 1680, 878
S = 2
PALETTE = ("#64d8ed", "#fa976b")
GOLD = "#ffdc6a"
WHITE = "#eef3ff"
GRAY = "#9faec8"
EDGES = (*BONE_EDGES, (1, 5), (5, 9), (9, 13), (13, 17))


@lru_cache
def font(size, bold):
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return ImageFont.truetype(
        str(path / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size * S
    )


def draw_hands(draw, frame, center, active, side=False):
    # Project with a common scale and orthonormal view basis, sort joints by depth.
    if side:
        frame = frame[:1]
        view = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]])
        origin = [0, -0.044, 0.035]
        scale = 1320
    else:
        view = np.array([[1, 0, 0], [0, -0.96, -0.28], [0, -0.28, 0.96]])
        origin = [0, -0.052, 0.02]
        scale = 1200
    points = (frame - origin) @ view.T * scale
    points[:, :, :2] += center
    layers = []
    for h, hand in enumerate(points):
        for i, j in EDGES:
            a, b = hand[[i, j]]
            layers.append(((a[2] + b[2]) / 2, h, i, j))
        for i, p in enumerate(hand):
            layers.append((p[2] + 1, h, i, i))
    for _, h, i, j in sorted(layers):
        a = tuple(points[h, i, :2] * S)
        b = tuple(points[h, j, :2] * S)
        color = PALETTE[h]
        if i != j:
            draw.line([a, b], color, width=4 * S)
        else:
            x, y = a
            hit = (h, i) in active
            r = (10 if hit else 8 if i == 0 else 6 if i in FINGERTIP_INDICES else 5) * S
            draw.ellipse(
                (x - r, y - r, x + r, y + r), GOLD if hit else color, outline="#132031", width=S
            )


def render(root):
    meta = json.loads((root / "comparison.json").read_text())
    with np.load(root / "comparison.npz") as file:
        clips = [file[k] for k in ("old", "reference", "new")]
    n = len(clips[0])
    base = Image.new("RGB", (W * S, H * S), "#0c1320")
    draw = ImageDraw.Draw(base)

    def label(x, y, text, size=20, color=WHITE, bold=False, anchor="lm"):
        draw.text((x * S, y * S), text, fill=color, font=font(size, bold), anchor=anchor)

    def line(x, y, x2, y2, color="#273447", width=1):
        draw.line((x * S, y * S, x2 * S, y2 * S), fill=color, width=width * S)

    label(40, 39, "GHOSTTYPE", 23, WHITE, True)
    label(222, 39, "/    Typing motion study", 22, GRAY)
    label(40, 96, "Same keys, fingers and timing", 21, GRAY)
    titles = ["Original simulation", "Recorded motion", "Motion matching"]
    subtitles = [
        "Procedural IK",
        "Participant " + meta["uid"],
        "Source participant " + meta["donor"],
    ]
    for k, cx in enumerate([290, 840, 1390]):
        x = cx - 260
        draw.rounded_rectangle(
            (x * S, 145 * S, (x + 520) * S, 740 * S), radius=18 * S, fill="#121e30"
        )
        label(x + 24, 182, titles[k], 24, WHITE, True)
        label(x + 24, 214, subtitles[k], 17, GRAY)
        for gx in range(cx - 224, cx + 225, 32):
            line(gx, 243, gx, 534, "#1c2b3e")
        for gy in range(245, 536, 32):
            line(x + 14, gy, x + 506, gy, "#1c2b3e")
        line(x + 18, 548, x + 502, 548)
        label(x + 24, 576, "LEFT HAND   /   SIDE VIEW", 14, GRAY, True)
        line(x + 22, 713, x + 498, 713, "#36465a")
    label(40, 786, "Left", 18, PALETTE[0], True)
    label(108, 786, "Right", 18, PALETTE[1], True)
    label(190, 786, "Active fingertip", 18, GOLD, True)
    label(W - 40, 786, "Physical keyboard   /   60 Hz trajectories", 18, GRAY, False, "rm")
    label(
        40,
        838,
        "Adapted from How We Type · Feit, Weir & Oulasvirta, CHI 2016 · "
        "doi.org/10.5281/zenodo.4047775 · CC BY-NC 4.0",
        16,
        GRAY,
    )
    events = meta["events"]
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "60",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-metadata",
            "comment=" + meta["credit"],
            "-movflags",
            "+faststart",
            str(root / "comparison.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for speed in (1, 3):
            for t in range(n):
                img = base.copy()
                draw = ImageDraw.Draw(img)
                active = set()
                label(
                    W - 40,
                    39,
                    "Real time" if speed == 1 else "Slow motion   /   ⅓ speed",
                    21,
                    GOLD,
                    True,
                    "rm",
                )
                for j, e in enumerate(events):
                    token = e["token"]
                    hit = e["frame_press"] <= t <= e["frame_release"]
                    if hit:
                        h, d = finger_to_hand_digit(e["finger_id"])
                        active.add((h, 4 + 4 * d))
                    label(
                        634 + j * 30,
                        97,
                        "·" if token == "space" else token,
                        27,
                        GOLD if hit else WHITE if t >= e["frame_peak"] else "#60728c",
                        True,
                    )
                line(40, 129, 40 + 1600 * t / (n - 1), 129, GOLD, 2)
                for clip, cx in zip(clips, [290, 840, 1390], strict=True):
                    draw_hands(draw, clip[t], (cx, 390), active)
                    draw_hands(draw, clip[t], (cx, 660), active, True)
                frame = img.resize((W, H), Image.Resampling.BILINEAR)
                if speed == 1 and t == events[3]["frame_peak"]:
                    frame.save(root / "comparison.png")
                proc.stdin.write(frame.tobytes() * speed)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg encoding failed")


if __name__ == "__main__":
    render(Path("outputs/mocap"))
