"""2-finger home-row QWERTY calibration in normalized camera coordinates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

# Normalized key-pitch offsets relative to home-row center (0, 0).
# Image/top-down convention: +x = right, +y = down (toward user / spacebar).
# Matches research/sim_v1/keyboard.py horizontal layout with y negated for image coords.
HOME_F_PITCH: tuple[float, float] = (-1.25, 0.0)
HOME_J_PITCH: tuple[float, float] = (1.75, 0.0)
HOME_MID_X: float = (HOME_F_PITCH[0] + HOME_J_PITCH[0]) * 0.5  # 0.25
HOME_MID_Y: float = 0.0
HOME_FJ_DISTANCE_PITCHES: float = HOME_J_PITCH[0] - HOME_F_PITCH[0]  # 3.0

# Keyboard bounding box in key-pitch units.
KB_X_MIN: float = -5.25
KB_X_MAX: float = 7.25
KB_Y_MIN: float = -2.65
KB_Y_MAX: float = 2.65


@dataclass(frozen=True)
class KeySpec:
    """Single key geometry in key-pitch units relative to home-row center."""

    token: str
    label: str
    cx: float
    cy: float
    width: float = 1.0
    height: float = 1.0

    def contains(self, kx: float, ky: float) -> bool:
        """Return True if (kx, ky) in pitch units falls inside this key rectangle."""
        return abs(kx - self.cx) <= self.width * 0.5 and abs(ky - self.cy) <= self.height * 0.5

    def rect_distance(self, kx: float, ky: float) -> float:
        """Euclidean distance in pitch units from (kx, ky) to this key rectangle."""
        dx = max(abs(kx - self.cx) - self.width * 0.5, 0.0)
        dy = max(abs(ky - self.cy) - self.height * 0.5, 0.0)
        return math.hypot(dx, dy)

    def corners_pitch(self) -> tuple[tuple[float, float], ...]:
        """Return the 4 rectangle corners in clockwise order (pitch units)."""
        hw = self.width * 0.5
        hh = self.height * 0.5
        return (
            (self.cx - hw, self.cy - hh),
            (self.cx + hw, self.cy - hh),
            (self.cx + hw, self.cy + hh),
            (self.cx - hw, self.cy + hh),
        )


def _build_key_specs() -> tuple[KeySpec, ...]:
    specs: list[KeySpec] = [
        # Top-right backspace key (y = -2.0 matching sim_v1 row spacing)
        KeySpec(token="backspace", label="⌫", cx=6.0, cy=-2.0, width=2.2, height=1.0),
    ]
    # Top alpha row (y = -1.0)
    for idx, ch in enumerate("qwertyuiop"):
        specs.append(KeySpec(token=ch, label=ch.upper(), cx=-4.5 + idx, cy=-1.0))
    # Home row (y = 0.0)
    for idx, ch in enumerate("asdfghjkl"):
        specs.append(KeySpec(token=ch, label=ch.upper(), cx=-4.25 + idx, cy=0.0))
    # Bottom alpha + punctuation row (y = +1.0)
    for idx, ch in enumerate("zxcvbnm,."):
        specs.append(KeySpec(token=ch, label=ch.upper(), cx=-3.75 + idx, cy=1.0))
    # Spacebar row (y = +2.0)
    specs.append(KeySpec(token="space", label="SPACE", cx=0.0, cy=2.0, width=5.5, height=1.0))
    return tuple(specs)


KEY_SPECS: tuple[KeySpec, ...] = _build_key_specs()
KEY_SPEC_MAP: dict[str, KeySpec] = {spec.token: spec for spec in KEY_SPECS}


def _validate_aspect_ratio(aspect_ratio: float) -> float:
    ar = float(aspect_ratio)
    if not math.isfinite(ar) or ar <= 0.0:
        raise ValueError(f"aspect_ratio must be a finite positive number, got {aspect_ratio!r}")
    return ar


@dataclass(frozen=True)
class KeyboardCalibration:
    """Rigid 2D similarity transform in isotropic camera coordinates <-> keyboard pitch space.

    Normalized image coordinates (x, y) are converted to isotropic (x * aspect_ratio, y)
    so keys remain square and un-sheared under rotation on non-square frames (e.g. 16:9).
    """

    center_x: float
    center_y: float
    angle: float  # radians, +angle rotates +x axis toward +y (clockwise in image coords)
    pitch: float  # isotropic (y-normalized) distance per key width
    calibrated: bool = False
    aspect_ratio: float = 16.0 / 9.0

    @classmethod
    def default(cls, aspect_ratio: float = 16.0 / 9.0) -> KeyboardCalibration:
        """Default centered keyboard rectangle in normalized [0, 1] camera coordinates."""
        ar = _validate_aspect_ratio(aspect_ratio)
        return cls(
            center_x=0.46,
            center_y=0.58,
            angle=0.0,
            pitch=0.09,
            calibrated=False,
            aspect_ratio=ar,
        )

    @classmethod
    def from_home_keys(
        cls,
        f_xy: tuple[float, float],
        j_xy: tuple[float, float],
        *,
        aspect_ratio: float = 16.0 / 9.0,
    ) -> KeyboardCalibration:
        """Calibrate center, rotation angle, and key pitch from F and J fingertips.

        Distance between F and J equals 3 key widths in isotropic pixel space.
        """
        ar = _validate_aspect_ratio(aspect_ratio)
        fx, fy = float(f_xy[0]), float(f_xy[1])
        jx, jy = float(j_xy[0]), float(j_xy[1])
        if not all(math.isfinite(v) for v in (fx, fy, jx, jy)):
            raise ValueError("Calibration coordinates must be finite numbers.")

        fx_iso = fx * ar
        jx_iso = jx * ar
        dx = jx_iso - fx_iso
        dy = jy - fy
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            raise ValueError("F and J fingertips are too close to calibrate.")

        pitch = dist / HOME_FJ_DISTANCE_PITCHES
        angle = math.atan2(dy, dx)
        mid_x_iso = 0.5 * (fx_iso + jx_iso)
        mid_y = 0.5 * (fy + jy)

        # Home midpoint in pitch space is (HOME_MID_X, HOME_MID_Y).
        # Shift back along rotated pitch axes to recover keyboard origin (0, 0).
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        center_x_iso = mid_x_iso - pitch * (HOME_MID_X * cos_a - HOME_MID_Y * sin_a)
        center_y = mid_y - pitch * (HOME_MID_X * sin_a + HOME_MID_Y * cos_a)

        return cls(
            center_x=center_x_iso / ar,
            center_y=center_y,
            angle=angle,
            pitch=pitch,
            calibrated=True,
            aspect_ratio=ar,
        )

    def with_aspect_ratio(self, aspect_ratio: float) -> KeyboardCalibration:
        """Return a copy of this calibration using a new aspect ratio."""
        ar = _validate_aspect_ratio(aspect_ratio)
        return KeyboardCalibration(
            center_x=self.center_x,
            center_y=self.center_y,
            angle=self.angle,
            pitch=self.pitch,
            calibrated=self.calibrated,
            aspect_ratio=ar,
        )

    def world_to_keyboard(self, x: float, y: float) -> tuple[float, float]:
        """Project normalized camera (x, y) into keyboard key-pitch coordinates (kx, ky)."""
        dx = (x - self.center_x) * self.aspect_ratio
        dy = y - self.center_y
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        inv_pitch = 1.0 / self.pitch
        kx = (dx * cos_a + dy * sin_a) * inv_pitch
        ky = (-dx * sin_a + dy * cos_a) * inv_pitch
        return kx, ky

    def keyboard_to_world(self, kx: float, ky: float) -> tuple[float, float]:
        """Project keyboard key-pitch coordinates (kx, ky) into normalized camera (x, y)."""
        cos_a = math.cos(self.angle)
        sin_a = math.sin(self.angle)
        x_iso = self.center_x * self.aspect_ratio + self.pitch * (kx * cos_a - ky * sin_a)
        y = self.center_y + self.pitch * (kx * sin_a + ky * cos_a)
        return x_iso / self.aspect_ratio, y

    def in_bounds(self, kx: float, ky: float) -> bool:
        """Return True if (kx, ky) lies inside the keyboard bounding box."""
        return KB_X_MIN <= kx <= KB_X_MAX and KB_Y_MIN <= ky <= KB_Y_MAX

    def locate_key(self, x: float, y: float) -> str | None:
        """Return nearest key token inside keyboard bounds, or None if outside bounds."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        kx, ky = self.world_to_keyboard(x, y)
        if not self.in_bounds(kx, ky):
            return None

        best_spec: KeySpec | None = None
        best_dist = float("inf")
        for spec in KEY_SPECS:
            if spec.contains(kx, ky):
                return spec.token
            dist = spec.rect_distance(kx, ky)
            if dist < best_dist:
                best_dist = dist
                best_spec = spec

        return best_spec.token if best_spec is not None else None

    def export_overlay(self) -> dict[str, Any]:
        """Export normalized key polygons and keyboard bounds for canvas rendering."""
        bounds_pitch = (
            (KB_X_MIN, KB_Y_MIN),
            (KB_X_MAX, KB_Y_MIN),
            (KB_X_MAX, KB_Y_MAX),
            (KB_X_MIN, KB_Y_MAX),
        )
        keys = []
        for spec in KEY_SPECS:
            poly = [
                [round(wx, 5), round(wy, 5)]
                for wx, wy in (self.keyboard_to_world(px, py) for px, py in spec.corners_pitch())
            ]
            cx, cy = self.keyboard_to_world(spec.cx, spec.cy)
            keys.append(
                {
                    "token": spec.token,
                    "label": spec.label,
                    "polygon": poly,
                    "center": [round(cx, 5), round(cy, 5)],
                }
            )
        return {
            "calibrated": self.calibrated,
            "aspect_ratio": round(self.aspect_ratio, 5),
            "center": [round(self.center_x, 5), round(self.center_y, 5)],
            "angle": round(self.angle, 5),
            "pitch": round(self.pitch, 5),
            "bounds": [
                [round(wx, 5), round(wy, 5)]
                for wx, wy in (self.keyboard_to_world(px, py) for px, py in bounds_pitch)
            ],
            "keys": keys,
        }
