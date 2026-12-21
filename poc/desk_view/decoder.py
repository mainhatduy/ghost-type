"""Keyboard-free neural decoder adapter for the MacBook Desk View PoC."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from research.typeanywhere_v1.pipeline import (
    DEFAULT_MODEL_DIR,
    GhostTypeNeuralDecoder,
)

_NUM_LANDMARKS = 21


@dataclass(frozen=True)
class TapPayload:
    """JSON-serializable tap pulse event emitted over WebSocket."""

    finger_id: int
    finger_name: str
    tap_prob: float
    raw_token: str
    frame: int
    timestamp_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "finger_id": self.finger_id,
            "finger_name": self.finger_name,
            "tap_prob": round(self.tap_prob, 4),
            "raw_token": self.raw_token,
            "frame": self.frame,
            "timestamp_ms": round(self.timestamp_ms, 2),
        }


class BaseDecoder(Protocol):
    """Protocol implemented by neural decoders (and test mocks) for the PoC server."""

    def decode(self, payload: dict[str, Any]) -> list[TapPayload]: ...

    def commit(self, text: str | None = None) -> str: ...

    def backspace_text(self) -> None: ...

    def clear_compose(self) -> None: ...

    def clear_text(self) -> None: ...

    def update_config(self, config: dict[str, Any]) -> None: ...

    def reset(self) -> None: ...

    def get_state(self) -> dict[str, Any]: ...


def _parse_point(raw: Any) -> tuple[float, float, float] | None:
    if isinstance(raw, dict) and "x" in raw and "y" in raw:
        x = float(raw["x"])
        y = float(raw["y"])
        z = float(raw.get("z", 0.0))
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        x = float(raw[0])
        y = float(raw[1])
        z = float(raw[2]) if len(raw) >= 3 else 0.0
    else:
        return None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        return None
    return (x, y, z)


def parse_hands_payload(
    payload: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse MediaPipe JSON `hands` into `(2, 21, 3)` float32, `(2,)` bool, and hand count."""
    landmarks = np.zeros((2, _NUM_LANDMARKS, 3), dtype=np.float32)
    present = np.zeros(2, dtype=bool)
    raw_hands = payload.get("hands")
    if not isinstance(raw_hands, list):
        return landmarks, present, 0

    count = 0
    for raw_hand in raw_hands[:2]:
        if not isinstance(raw_hand, list) or len(raw_hand) != _NUM_LANDMARKS:
            continue
        pts = np.zeros((_NUM_LANDMARKS, 3), dtype=np.float32)
        valid = True
        for j, item in enumerate(raw_hand):
            parsed = _parse_point(item)
            if parsed is None:
                valid = False
                break
            pts[j] = parsed
        if valid:
            landmarks[count] = pts
            present[count] = True
            count += 1
    return landmarks, present, count


class NeuralPoCDecoder:
    """Adapter wrapping `GhostTypeNeuralDecoder` for the FastAPI WebSocket PoC."""

    def __init__(
        self,
        neural: GhostTypeNeuralDecoder | None = None,
        *,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        device: str = "auto",
        tap_threshold: float | None = None,
        mirrored: bool = False,
    ) -> None:
        self.neural: GhostTypeNeuralDecoder = (
            neural
            if neural is not None
            else GhostTypeNeuralDecoder.from_checkpoint_dir(
                model_dir,
                device=device,
                tap_threshold=tap_threshold,
                mirrored=mirrored,
            )
        )
        self._last_hand_count: int = 0
        self._last_latency_ms: float = 0.0
        self._last_tap_prob: float = 0.0

    def decode(self, payload: dict[str, Any]) -> list[TapPayload]:
        landmarks, present, count = parse_hands_payload(payload)
        self._last_hand_count = count
        raw_ts = payload.get("timestamp_ms")
        ts_s = float(raw_ts) / 1000.0 if raw_ts is not None else None
        ts_ms = float(raw_ts) if raw_ts is not None else 0.0

        res = self.neural.step(landmarks, present, timestamp_s=ts_s)
        self._last_latency_ms = res.latency_ms
        self._last_tap_prob = res.tap_prob

        taps: list[TapPayload] = []
        if res.tap_detected and res.tap_event is not None:
            taps.append(
                TapPayload(
                    finger_id=res.tap_event.finger_id,
                    finger_name=res.tap_event.finger_name,
                    tap_prob=res.tap_event.tap_prob,
                    raw_token=res.tap_event.raw_token,
                    frame=res.tap_event.frame,
                    timestamp_ms=ts_ms,
                )
            )
        return taps

    def commit(self, text: str | None = None) -> str:
        return self.neural.commit(text)

    def backspace_text(self) -> None:
        self.neural.backspace()

    def clear_compose(self) -> None:
        self.neural.clear_compose()

    def clear_text(self) -> None:
        self.neural.clear_all()

    def update_config(self, config: dict[str, Any]) -> None:
        if "tap_threshold" in config:
            self.neural.set_tap_threshold(float(config["tap_threshold"]))
        if "mirrored" in config:
            self.neural.set_mirrored(bool(config["mirrored"]))
        if "aspect_ratio" in config:
            ar = float(config["aspect_ratio"])
            if math.isfinite(ar) and ar > 0:
                self.neural.features.aspect_ratio = ar

    def reset(self) -> None:
        self.neural.reset_stream()
        self.neural.clear_all()
        self._last_hand_count = 0
        self._last_latency_ms = 0.0
        self._last_tap_prob = 0.0

    def get_state(self) -> dict[str, Any]:
        return {
            "compose_text": self.neural.compose_text,
            "candidates": list(self.neural.candidates),
            "committed_text": self.neural.committed_text,
            "text": self.neural.committed_text,
            "hands": self._last_hand_count,
            "last_finger": self.neural.last_finger,
            "latency_ms": round(self._last_latency_ms, 2),
            "tap_prob": round(self._last_tap_prob, 4),
            "config": {
                "tap_threshold": round(self.neural.tap_threshold, 3),
                "mirrored": self.neural.features.mirrored,
                "aspect_ratio": round(self.neural.features.aspect_ratio, 4),
            },
        }
