"""Physical-scale English QWERTY virtual keyboard with affine & drift transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Standard ANSI key pitch in meters (19.05 mm)
KEY_PITCH: float = 0.01905

# Locked PoC vocabulary tokens
VOCAB_TOKENS: tuple[str, ...] = (
    *"abcdefghijklmnopqrstuvwxyz",
    "space",
    "backspace",
    ".",
    ",",
    "'",
    "?",
    "!",
    "-",
)

# Canonical 2D key centers in meters relative to home-row center (0, 0).
# +x = right, +y = forward (away from user), z = 0 (typing surface).
_CANONICAL_KEY_POSITIONS: dict[str, tuple[float, float]] = {
    # Number / symbol row (y = +2 * pitch)
    "!": (-4.75 * KEY_PITCH, 2.0 * KEY_PITCH),
    "-": (5.50 * KEY_PITCH, 2.0 * KEY_PITCH),
    "backspace": (6.75 * KEY_PITCH, 2.0 * KEY_PITCH),
    # Top alpha row (y = +1 * pitch)
    "q": (-4.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "w": (-3.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "e": (-2.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "r": (-1.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "t": (-0.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "y": (0.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "u": (1.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "i": (2.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "o": (3.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    "p": (4.50 * KEY_PITCH, 1.0 * KEY_PITCH),
    # Home row (y = 0)
    "a": (-4.25 * KEY_PITCH, 0.0),
    "s": (-3.25 * KEY_PITCH, 0.0),
    "d": (-2.25 * KEY_PITCH, 0.0),
    "f": (-1.25 * KEY_PITCH, 0.0),
    "g": (-0.25 * KEY_PITCH, 0.0),
    "h": (0.75 * KEY_PITCH, 0.0),
    "j": (1.75 * KEY_PITCH, 0.0),
    "k": (2.75 * KEY_PITCH, 0.0),
    "l": (3.75 * KEY_PITCH, 0.0),
    "'": (5.75 * KEY_PITCH, 0.0),
    # Bottom alpha row (y = -1 * pitch)
    "z": (-3.75 * KEY_PITCH, -1.0 * KEY_PITCH),
    "x": (-2.75 * KEY_PITCH, -1.0 * KEY_PITCH),
    "c": (-1.75 * KEY_PITCH, -1.0 * KEY_PITCH),
    "v": (-0.75 * KEY_PITCH, -1.0 * KEY_PITCH),
    "b": (0.25 * KEY_PITCH, -1.0 * KEY_PITCH),
    "n": (1.25 * KEY_PITCH, -1.0 * KEY_PITCH),
    "m": (2.25 * KEY_PITCH, -1.0 * KEY_PITCH),
    ",": (3.25 * KEY_PITCH, -1.0 * KEY_PITCH),
    ".": (4.25 * KEY_PITCH, -1.0 * KEY_PITCH),
    "?": (5.25 * KEY_PITCH, -1.0 * KEY_PITCH),
    # Spacebar row (y = -2 * pitch)
    "space": (0.0, -2.0 * KEY_PITCH),
}

# Canonical bounding box for normalized (rel_x, rel_y) in [0, 1]
_X_MIN: float = -5.5 * KEY_PITCH
_X_MAX: float = 7.5 * KEY_PITCH
_Y_MIN: float = -2.5 * KEY_PITCH
_Y_MAX: float = 2.5 * KEY_PITCH

_SPACEBAR_HALF_WIDTH: float = 2.75 * KEY_PITCH


def char_to_token(ch: str) -> str:
    """Convert a character from target text to a canonical keyboard token."""
    if ch == " ":
        return "space"
    if ch == "\b":
        return "backspace"
    low = ch.lower()
    if low not in _CANONICAL_KEY_POSITIONS:
        raise ValueError(f"Unsupported character for locked PoC QWERTY vocabulary: {ch!r}")
    return low


def token_to_char(token: str) -> str | None:
    """Convert a keyboard token to its character (None for backspace)."""
    if token == "space":
        return " "
    if token == "backspace":
        return None
    if len(token) == 1:
        return token
    raise ValueError(f"Unknown token: {token!r}")


def apply_backspaces(tokens: list[str]) -> str:
    """Reconstruct final text by applying emitted key tokens including backspace."""
    buf: list[str] = []
    for tok in tokens:
        if tok == "backspace":
            if buf:
                buf.pop()
        else:
            ch = token_to_char(tok)
            if ch is not None:
                buf.append(ch)
    return "".join(buf)


def neighboring_keys(token: str, rng: np.random.Generator) -> str:
    """Sample a plausible adjacent key for typo simulation."""
    if token in ("space", "backspace"):
        return token
    cx, cy = _CANONICAL_KEY_POSITIONS[token]
    candidates: list[tuple[float, str]] = []
    for other, (ox, oy) in _CANONICAL_KEY_POSITIONS.items():
        if other in ("space", "backspace", token):
            continue
        dist = float(np.hypot(ox - cx, oy - cy))
        if dist <= 1.6 * KEY_PITCH:
            candidates.append((dist, other))
    if not candidates:
        return token
    candidates.sort(key=lambda item: item[0])
    top = [k for _, k in candidates[:4]]
    return str(rng.choice(top))


@dataclass(frozen=True)
class KeyboardTransform:
    """Per-persona affine variation and slow spatial drift on the typing plane."""

    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation_rad: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    drift_vx: float = 0.0
    drift_vy: float = 0.0


class VirtualKeyboard:
    """Physical-scale QWERTY virtual keyboard with persona-specific geometry."""

    def __init__(self, transform: KeyboardTransform | None = None) -> None:
        self.transform = transform or KeyboardTransform()
        c = float(np.cos(self.transform.rotation_rad))
        s = float(np.sin(self.transform.rotation_rad))
        self._rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        self._rot_inv = self._rot.T

    @staticmethod
    def sample_transform(
        rng: np.random.Generator,
        drift_rate: float = 0.001,
    ) -> KeyboardTransform:
        """Sample a realistic per-persona keyboard affine transform and drift."""
        base_scale = float(rng.uniform(0.88, 1.14))
        aspect = float(rng.uniform(0.95, 1.05))
        angle = float(rng.uniform(-0.10, 0.10))
        tx = float(rng.uniform(-0.025, 0.025))
        ty = float(rng.uniform(-0.020, 0.020))
        drift_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        drift_speed = float(rng.uniform(0.0, drift_rate))
        return KeyboardTransform(
            scale_x=base_scale * aspect,
            scale_y=base_scale / aspect,
            rotation_rad=angle,
            tx=tx,
            ty=ty,
            drift_vx=drift_speed * float(np.cos(drift_angle)),
            drift_vy=drift_speed * float(np.sin(drift_angle)),
        )

    @staticmethod
    def canonical_xy(token: str, finger_x_hint: float | None = None) -> np.ndarray:
        """Return canonical 2D position (meters) for a key token."""
        if token not in _CANONICAL_KEY_POSITIONS:
            raise ValueError(f"Unknown key token: {token!r}")
        x, y = _CANONICAL_KEY_POSITIONS[token]
        if token == "space" and finger_x_hint is not None:
            x = float(np.clip(finger_x_hint, -_SPACEBAR_HALF_WIDTH, _SPACEBAR_HALF_WIDTH))
        return np.array([x, y], dtype=np.float64)

    def canonical_to_world(self, xy: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Map canonical 2D coordinates (meters) to 3D world coordinates at time t."""
        scaled = np.array(
            [xy[0] * self.transform.scale_x, xy[1] * self.transform.scale_y],
            dtype=np.float64,
        )
        rotated = self._rot @ scaled
        wx = rotated[0] + self.transform.tx + self.transform.drift_vx * t
        wy = rotated[1] + self.transform.ty + self.transform.drift_vy * t
        return np.array([wx, wy, 0.0], dtype=np.float64)

    def world_to_canonical(self, xy: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Inverse-map 2D/3D world coordinates at time t back to canonical keyboard meters."""
        dx = float(xy[0]) - self.transform.tx - self.transform.drift_vx * t
        dy = float(xy[1]) - self.transform.ty - self.transform.drift_vy * t
        unrot = self._rot_inv @ np.array([dx, dy], dtype=np.float64)
        return np.array(
            [unrot[0] / self.transform.scale_x, unrot[1] / self.transform.scale_y],
            dtype=np.float64,
        )

    @staticmethod
    def canonical_to_rel(xy: np.ndarray) -> tuple[float, float]:
        """Normalize canonical keyboard meters to [0, 1] x [0, 1] virtual coordinates."""
        rel_x = (float(xy[0]) - _X_MIN) / (_X_MAX - _X_MIN)
        rel_y = (float(xy[1]) - _Y_MIN) / (_Y_MAX - _Y_MIN)
        return (rel_x, rel_y)

    def world_to_rel(self, xy: np.ndarray, t: float = 0.0) -> tuple[float, float]:
        """Convert world tap position at time t to normalized (rel_x, rel_y)."""
        canon = self.world_to_canonical(xy, t=t)
        return self.canonical_to_rel(canon)

    def key_world_pos(
        self,
        token: str,
        t: float = 0.0,
        finger_x_hint: float | None = None,
    ) -> np.ndarray:
        """Return 3D world position (x, y, 0) of a key at time t."""
        c_xy = self.canonical_xy(token, finger_x_hint=finger_x_hint)
        return self.canonical_to_world(c_xy, t=t)

    @staticmethod
    def all_canonical_keys() -> dict[str, tuple[float, float]]:
        """Return a copy of all canonical key centers in normalized (rel_x, rel_y)."""
        return {
            tok: VirtualKeyboard.canonical_to_rel(np.array(pos, dtype=np.float64))
            for tok, pos in _CANONICAL_KEY_POSITIONS.items()
        }
