"""Modular top-down tap decoder for MacBook Desk View MediaPipe landmarks."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Protocol

from poc.desk_view.calibration import KeyboardCalibration
from research.sim_v1.hand_model import (
    DIGIT_JOINTS,
    FINGERTIP_INDICES,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    PINKY_MCP,
    THUMB_TIP,
    WRIST,
)
from research.sim_v1.keyboard import token_to_char

# Map fingertip landmark index -> MCP landmark index
_TIP_TO_MCP: dict[int, int] = {tip: mcp for mcp, _pip, _dip, tip in DIGIT_JOINTS}
_HAND_SLOTS: tuple[str, str] = ("left", "right")
_NUM_LANDMARKS: int = 21


@dataclass(frozen=True)
class TapEvent:
    """Single detected fingertip tap mapped to a keyboard token."""

    token: str
    hand: str
    finger_index: int
    x: float
    y: float
    timestamp_ms: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "token": self.token,
            "hand": self.hand,
            "finger_index": self.finger_index,
            "x": round(self.x, 5),
            "y": round(self.y, 5),
            "timestamp_ms": round(self.timestamp_ms, 2),
            "score": round(self.score, 4),
        }


class BaseDecoder(Protocol):
    """Protocol implemented by geometric and future neural tap decoders."""

    def decode(self, payload: dict[str, Any]) -> list[TapEvent]: ...

    def calibrate(
        self,
        f_xy: tuple[float, float] | None = None,
        j_xy: tuple[float, float] | None = None,
        aspect_ratio: float | None = None,
    ) -> dict[str, Any]: ...

    def update_config(self, config: dict[str, Any]) -> dict[str, Any]: ...

    def clear_text(self) -> str: ...

    def backspace_text(self) -> str: ...

    def reset(self) -> None: ...

    def get_state(self) -> dict[str, Any]: ...


_ROLLING_WINDOW_MS: float = 120.0


@dataclass
class _FingerHistory:
    ratio: float
    rel_z: float
    x: float
    y: float
    timestamp_ms: float
    window: deque[tuple[float, float, float]] = field(default_factory=deque)
    last_tap_ms: float = -1e9
    needs_rebound: bool = False
    tap_ratio: float = 0.0
    tap_rel_z: float = 0.0


def _parse_point(raw: Any) -> tuple[float, float, float] | None:
    """Extract a finite (x, y, z) tuple from a dict or sequence landmark."""
    if isinstance(raw, dict):
        try:
            x = float(raw.get("x", math.nan))
            y = float(raw.get("y", math.nan))
            z = float(raw.get("z", 0.0))
        except (TypeError, ValueError):
            return None
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        try:
            x = float(raw[0])
            y = float(raw[1])
            z = float(raw[2]) if len(raw) >= 3 else 0.0
        except (TypeError, ValueError):
            return None
    else:
        return None

    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x, y, z)


def _parse_hand(raw_landmarks: Any) -> list[tuple[float, float, float]] | None:
    """Validate and parse a 21-landmark hand list; returns None if malformed."""
    if not isinstance(raw_landmarks, (list, tuple)) or len(raw_landmarks) != _NUM_LANDMARKS:
        return None
    pts: list[tuple[float, float, float]] = []
    for item in raw_landmarks:
        pt = _parse_point(item)
        if pt is None:
            return None
        pts.append(pt)
    return pts


def _extract_hands(
    payload: dict[str, Any],
) -> list[tuple[str, list[tuple[float, float, float]], list[tuple[float, float, float]] | None]]:
    """Extract (slot, landmarks, optional world_landmarks) handling swapped handedness."""
    raw_hands = payload.get("hands") or payload.get("landmarks") or []
    raw_handedness = payload.get("handedness") or []
    raw_world = payload.get("world_landmarks") or []

    if not isinstance(raw_hands, (list, tuple)):
        return []

    parsed: list[
        tuple[
            str | None,
            list[tuple[float, float, float]],
            list[tuple[float, float, float]] | None,
        ]
    ] = []

    for idx, entry in enumerate(raw_hands):
        lm = _parse_hand(entry)
        if lm is None:
            continue

        label: str | None = None
        if isinstance(raw_handedness, (list, tuple)) and idx < len(raw_handedness):
            raw_lbl = raw_handedness[idx]
            if isinstance(raw_lbl, str):
                low = raw_lbl.strip().lower()
                if "left" in low:
                    label = "left"
                elif "right" in low:
                    label = "right"

        world_lm: list[tuple[float, float, float]] | None = None
        if isinstance(raw_world, (list, tuple)) and idx < len(raw_world):
            world_lm = _parse_hand(raw_world[idx])

        parsed.append((label, lm, world_lm))

    if not parsed:
        return []

    # Always sort two hands by leftmost WRIST x to avoid dorsal-hand handedness flicker
    # swapping finger histories in top-down Desk View.
    parsed = parsed[:2]
    if len(parsed) == 2:
        parsed.sort(key=lambda item: item[1][WRIST][0])
        return [
            ("left", parsed[0][1], parsed[0][2]),
            ("right", parsed[1][1], parsed[1][2]),
        ]

    # Single hand present
    lbl, lm, wlm = parsed[0]
    slot = lbl if lbl in _HAND_SLOTS else "right"
    return [(slot, lm, wlm)]


def _palm_plane_rel_z(
    lm: list[tuple[float, float, float]],
    tip_idx: int,
) -> float:
    """Compute signed z offset of a fingertip relative to the palm plane.

    Positive values correspond to moving away from a top-down camera (downward tap).
    """
    palm_z = (lm[WRIST][2] + lm[INDEX_MCP][2] + lm[PINKY_MCP][2]) / 3.0
    return lm[tip_idx][2] - palm_z


class DeskViewGeometricDecoder:
    """Top-down geometric tap decoder combining 2D flexion foreshortening and z impulse.

    Designed for MacBook Desk View cameras without requiring a trained neural checkpoint.
    """

    def __init__(
        self,
        calibration: KeyboardCalibration | None = None,
        *,
        sensitivity: float = 0.55,
        cooldown_ms: float = 160.0,
        max_lateral_speed: float = 5.5,
    ) -> None:
        self.calibration: KeyboardCalibration = calibration or KeyboardCalibration.default()
        self.sensitivity: float = float(min(max(sensitivity, 0.1), 1.0))
        self.cooldown_ms: float = float(max(cooldown_ms, 0.0))
        self.max_lateral_speed: float = float(max(max_lateral_speed, 0.1))

        self._history: dict[tuple[str, int], _FingerHistory] = {}
        self._last_index_tips: dict[str, tuple[float, float]] = {}
        self._text_chars: list[str] = []
        self.last_hand_count: int = 0

    @property
    def text(self) -> str:
        return "".join(self._text_chars)

    def _tap_threshold(self) -> float:
        """Map sensitivity [0.1, 1.0] to combined kinematic tap threshold.

        Higher sensitivity => lower threshold.
        """
        return 0.24 - 0.18 * self.sensitivity

    def _map_tap_token(self, finger_idx: int, x: float, y: float) -> str | None:
        """Map a fingertip tap to a keyboard token with thumb-space and top-right backspace."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        kx, ky = self.calibration.world_to_keyboard(x, y)
        if not self.calibration.in_bounds(kx, ky):
            return None

        # Thumb taps in the lower zone map to space.
        if finger_idx == THUMB_TIP and ky >= 0.85:
            return "space"

        # Top-right zone taps map to backspace.
        if kx >= 4.2 and ky <= -1.25:
            return "backspace"

        return self.calibration.locate_key(x, y)

    def _apply_token(self, token: str) -> None:
        if token == "backspace":
            if self._text_chars:
                self._text_chars.pop()
            return
        ch = token_to_char(token)
        if ch is not None:
            self._text_chars.append(ch)

    def decode(self, payload: dict[str, Any]) -> list[TapEvent]:
        """Decode one frame of MediaPipe landmarks into zero or more TapEvents."""
        raw_ts = payload.get("timestamp_ms")
        try:
            ts_ms = (
                float(raw_ts)
                if raw_ts is not None and math.isfinite(float(raw_ts))
                else time.monotonic() * 1000.0
            )
        except (TypeError, ValueError):
            ts_ms = time.monotonic() * 1000.0

        hands = _extract_hands(payload)
        self.last_hand_count = len(hands)
        if not hands:
            return []

        threshold = self._tap_threshold()
        events: list[TapEvent] = []
        active_index_tips: dict[str, tuple[float, float]] = {}

        ar = self.calibration.aspect_ratio
        rebound_threshold = max(0.04, threshold * 0.45)

        for slot, lm, world_lm in hands:
            wrist = lm[WRIST]
            mid_mcp = lm[MIDDLE_MCP]
            palm_scale = math.hypot((wrist[0] - mid_mcp[0]) * ar, wrist[1] - mid_mcp[1])
            if palm_scale < 1e-4 or not math.isfinite(palm_scale):
                continue

            # Track latest index fingertips for live 2-finger F & J calibration.
            active_index_tips[slot] = (lm[INDEX_TIP][0], lm[INDEX_TIP][1])

            if world_lm is not None:
                depth_lm = world_lm
                depth_scale = math.hypot(
                    depth_lm[WRIST][0] - depth_lm[MIDDLE_MCP][0],
                    depth_lm[WRIST][1] - depth_lm[MIDDLE_MCP][1],
                )
            else:
                depth_lm = lm
                depth_scale = palm_scale
            if depth_scale < 1e-4 or not math.isfinite(depth_scale):
                depth_scale = palm_scale

            for tip_idx in FINGERTIP_INDICES:
                mcp_idx = _TIP_TO_MCP[tip_idx]
                tip = lm[tip_idx]
                mcp = lm[mcp_idx]

                # 1. 2D flexion / foreshortening ratio in isotropic coords.
                ratio = math.hypot((tip[0] - mcp[0]) * ar, tip[1] - mcp[1]) / palm_scale
                # 2. Relative z offset to palm plane.
                rel_z = _palm_plane_rel_z(depth_lm, tip_idx) / depth_scale

                key = (slot, tip_idx)
                hist = self._history.get(key)
                if hist is None:
                    self._history[key] = _FingerHistory(
                        ratio=ratio,
                        rel_z=rel_z,
                        x=tip[0],
                        y=tip[1],
                        timestamp_ms=ts_ms,
                        window=deque([(ts_ms, ratio, rel_z)]),
                    )
                    continue

                dt_ms = ts_ms - hist.timestamp_ms
                if dt_ms <= 0.0:
                    continue
                dt_s = max(dt_ms / 1000.0, 1e-3)

                # Prune samples older than the 120 ms rolling window.
                while hist.window and (ts_ms - hist.window[0][0]) > _ROLLING_WINDOW_MS:
                    hist.window.popleft()

                # Require rebound after a tap before arming the next tap.
                if hist.needs_rebound:
                    rebounded = (ratio - hist.tap_ratio) >= rebound_threshold or (
                        hist.tap_rel_z - rel_z
                    ) >= rebound_threshold
                    if rebounded:
                        hist.needs_rebound = False

                if hist.window:
                    max_ratio = max(sample_ratio for _, sample_ratio, _ in hist.window)
                    min_rel_z = min(sample_z for _, _, sample_z in hist.window)
                    flex_drop = max(0.0, max_ratio - ratio)
                    z_impulse = max(0.0, rel_z - min_rel_z)
                    combined_score = flex_drop + 0.9 * z_impulse
                else:
                    combined_score = 0.0

                # Suppress false taps during fast lateral hand/finger travel.
                lateral_dist = math.hypot((tip[0] - hist.x) * ar, tip[1] - hist.y) / palm_scale
                lateral_speed = lateral_dist / dt_s

                in_cooldown = (ts_ms - hist.last_tap_ms) < self.cooldown_ms

                fired = False
                if (
                    not in_cooldown
                    and not hist.needs_rebound
                    and lateral_speed <= self.max_lateral_speed
                    and combined_score >= threshold
                ):
                    token = self._map_tap_token(tip_idx, tip[0], tip[1])
                    if token is not None:
                        self._apply_token(token)
                        hist.last_tap_ms = ts_ms
                        hist.needs_rebound = True
                        hist.tap_ratio = ratio
                        hist.tap_rel_z = rel_z
                        hist.window.clear()
                        fired = True
                        events.append(
                            TapEvent(
                                token=token,
                                hand=slot,
                                finger_index=tip_idx,
                                x=tip[0],
                                y=tip[1],
                                timestamp_ms=ts_ms,
                                score=combined_score,
                            )
                        )

                hist.ratio = ratio
                hist.rel_z = rel_z
                hist.x = tip[0]
                hist.y = tip[1]
                hist.timestamp_ms = ts_ms
                if not fired:
                    hist.window.append((ts_ms, ratio, rel_z))

        if active_index_tips:
            self._last_index_tips.update(active_index_tips)
        return events

    def calibrate(
        self,
        f_xy: tuple[float, float] | None = None,
        j_xy: tuple[float, float] | None = None,
        aspect_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Calibrate keyboard from explicit (F, J) coordinates or latest live index fingertips."""
        if f_xy is None or j_xy is None:
            left_tip = self._last_index_tips.get("left")
            right_tip = self._last_index_tips.get("right")
            if left_tip is None or right_tip is None:
                raise ValueError("Need both left (F) and right (J) index fingertips to calibrate.")
            # Sort left-to-right so swapped labels never invert the keyboard.
            f_xy, j_xy = sorted((left_tip, right_tip), key=lambda pt: pt[0])

        ar = aspect_ratio if aspect_ratio is not None else self.calibration.aspect_ratio
        self.calibration = KeyboardCalibration.from_home_keys(f_xy, j_xy, aspect_ratio=ar)
        return self.calibration.export_overlay()

    def update_config(self, config: dict[str, Any]) -> dict[str, Any]:
        """Update decoder configuration parameters."""
        if "sensitivity" in config:
            val = float(config["sensitivity"])
            if math.isfinite(val):
                self.sensitivity = min(max(val, 0.1), 1.0)
        if "cooldown_ms" in config:
            val = float(config["cooldown_ms"])
            if math.isfinite(val):
                self.cooldown_ms = max(val, 0.0)
        if "max_lateral_speed" in config:
            val = float(config["max_lateral_speed"])
            if math.isfinite(val):
                self.max_lateral_speed = max(val, 0.1)
        if "aspect_ratio" in config:
            val = float(config["aspect_ratio"])
            if math.isfinite(val) and val > 0.0:
                self.calibration = self.calibration.with_aspect_ratio(val)
        return self.get_config()

    def get_config(self) -> dict[str, Any]:
        return {
            "sensitivity": round(self.sensitivity, 3),
            "cooldown_ms": round(self.cooldown_ms, 1),
            "max_lateral_speed": round(self.max_lateral_speed, 2),
            "aspect_ratio": round(self.calibration.aspect_ratio, 5),
        }

    def clear_text(self) -> str:
        self._text_chars.clear()
        return ""

    def backspace_text(self) -> str:
        if self._text_chars:
            self._text_chars.pop()
        return self.text

    def reset(self) -> None:
        self._history.clear()
        self._last_index_tips.clear()
        self.last_hand_count = 0

    def get_state(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "hands": self.last_hand_count,
            "calibrated": self.calibration.calibrated,
            "config": self.get_config(),
            "overlay": self.calibration.export_overlay(),
        }
