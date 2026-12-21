"""Unit and integration tests for the keyboard-free GhostType Desk View neural PoC."""

from __future__ import annotations

import asyncio
import struct
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from poc.desk_view.decoder import TapPayload, parse_hands_payload
from poc.desk_view.native_camera import read_length_prefixed_frame
from poc.desk_view.server import create_app


class _FakeNeuralDecoder:
    """Lightweight offline mock decoder for fast FastAPI/WebSocket tests."""

    def __init__(self) -> None:
        self.compose_text: str = ""
        self.candidates: list[str] = []
        self.committed_text: str = ""
        self.hands: int = 0
        self.last_finger: str = "—"
        self.latency_ms: float = 2.5
        self.tap_prob: float = 0.0
        self.config: dict[str, Any] = {
            "tap_threshold": 0.45,
            "mirrored": False,
            "aspect_ratio": 1.7778,
        }
        self._frame_count = 0

    def decode(self, payload: dict[str, Any]) -> list[TapPayload]:
        _, _, count = parse_hands_payload(payload)
        self.hands = count
        self._frame_count += 1
        if count > 0 and self._frame_count == 2:
            self.last_finger = "R_INDEX"
            self.tap_prob = 0.91
            self.compose_text = "hello"
            self.candidates = ["hello", "hallo", "helo"]
            return [
                TapPayload(
                    finger_id=6,
                    finger_name="R_INDEX",
                    tap_prob=0.91,
                    raw_token="h",
                    frame=2,
                    timestamp_ms=float(payload.get("timestamp_ms", 0.0)),
                )
            ]
        return []

    def commit(self, text: str | None = None) -> str:
        chosen = self.compose_text if text is None else text
        chosen = chosen.strip()
        if chosen:
            if self.committed_text and not self.committed_text.endswith(" "):
                self.committed_text += " "
            self.committed_text += chosen
        self.clear_compose()
        return self.committed_text

    def backspace_text(self) -> None:
        if self.compose_text:
            self.compose_text = self.compose_text[:-1]
            self.candidates = [self.compose_text] if self.compose_text else []
        elif self.committed_text:
            self.committed_text = self.committed_text[:-1]

    def clear_compose(self) -> None:
        self.compose_text = ""
        self.candidates = []

    def clear_text(self) -> None:
        self.clear_compose()
        self.committed_text = ""
        self.last_finger = "—"

    def update_config(self, config: dict[str, Any]) -> None:
        for k in ("tap_threshold", "mirrored", "aspect_ratio"):
            if k in config:
                self.config[k] = config[k]

    def reset(self) -> None:
        self.clear_text()
        self._frame_count = 0

    def get_state(self) -> dict[str, Any]:
        return {
            "compose_text": self.compose_text,
            "candidates": list(self.candidates),
            "committed_text": self.committed_text,
            "text": self.committed_text,
            "hands": self.hands,
            "last_finger": self.last_finger,
            "latency_ms": self.latency_ms,
            "tap_prob": self.tap_prob,
            "config": dict(self.config),
        }


def _make_hand_dicts() -> list[dict[str, float]]:
    return [{"x": 0.4 + 0.005 * i, "y": 0.5 - 0.004 * i, "z": 0.0} for i in range(21)]


def test_parse_hands_payload() -> None:
    lm, present, count = parse_hands_payload({"hands": [_make_hand_dicts()]})
    assert lm.shape == (2, 21, 3)
    assert lm.dtype == np.float32
    assert bool(present[0]) is True
    assert bool(present[1]) is False
    assert count == 1


def test_index_is_keyboard_free() -> None:
    app = create_app(decoder=_FakeNeuralDecoder())
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "composeText" in html
    assert "candidateChips" in html
    assert "committedText" in html
    assert "tapThresholdSlider" in html
    assert "calibrateBtn" not in html
    assert "countdownOverlay" not in html
    assert "Calibrate" not in html


def test_websocket_compose_commit_candidate_backspace_clear_flow() -> None:
    app = create_app(decoder=_FakeNeuralDecoder())
    client = TestClient(app)

    state_resp = client.get("/api/state")
    assert state_resp.status_code == 200
    state_json = state_resp.json()
    assert "overlay" not in state_json
    assert "calibrated" not in state_json
    assert state_json["compose_text"] == ""
    assert state_json["committed_text"] == ""

    with client.websocket_connect("/ws") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "state"
        assert "overlay" not in init_msg
        assert "calibrated" not in init_msg

        # Config update
        ws.send_json({"type": "config", "config": {"tap_threshold": 0.6, "mirrored": True}})
        cfg_msg = ws.receive_json()
        assert cfg_msg["config"]["tap_threshold"] == 0.6
        assert cfg_msg["config"]["mirrored"] is True

        # Frame 1 (no tap)
        ws.send_json({"type": "frame", "timestamp_ms": 0.0, "hands": [_make_hand_dicts()]})
        upd1 = ws.receive_json()
        assert upd1["type"] == "update"
        assert upd1["taps"] == []
        assert upd1["hands"] == 1

        # Frame 2 (tap emitted -> compose bar populated)
        ws.send_json({"type": "frame", "timestamp_ms": 16.7, "hands": [_make_hand_dicts()]})
        upd2 = ws.receive_json()
        assert upd2["type"] == "update"
        assert len(upd2["taps"]) == 1
        assert upd2["taps"][0]["finger_name"] == "R_INDEX"
        assert upd2["compose_text"] == "hello"
        assert upd2["candidates"] == ["hello", "hallo", "helo"]

        # Commit selected candidate chip
        ws.send_json({"type": "commit", "text": "hallo"})
        committed_msg = ws.receive_json()
        assert committed_msg["type"] == "state"
        assert committed_msg["committed_text"] == "hallo"
        assert committed_msg["compose_text"] == ""
        assert committed_msg["candidates"] == []

        # Backspace committed text
        ws.send_json({"type": "backspace"})
        bs_msg = ws.receive_json()
        assert bs_msg["committed_text"] == "hall"

        # Clear all
        ws.send_json({"type": "clear"})
        clr_msg = ws.receive_json()
        assert clr_msg["committed_text"] == ""
        assert clr_msg["compose_text"] == ""


def test_read_length_prefixed_frame_roundtrip() -> None:
    payload = b"\xff\xd8\xff\xe0test-jpeg"
    frame_bytes = struct.pack(">I", len(payload)) + payload

    async def _run() -> bytes | None:
        reader = asyncio.StreamReader()
        reader.feed_data(frame_bytes)
        reader.feed_eof()
        return await read_length_prefixed_frame(reader)

    assert asyncio.run(_run()) == payload


def test_native_cameras_api_and_websocket_stream(tmp_path: Path) -> None:
    fake_cams = [{"id": "desk-1", "name": "MacBook Pro Desk View Camera"}]
    fake_jpeg = b"\xff\xd8\xff\xe0fakeframe\xff\xd9"

    async def _fake_stream(device_id: str | None) -> AsyncIterator[bytes]:
        assert device_id == "desk-1"
        yield fake_jpeg

    app = create_app(
        decoder=_FakeNeuralDecoder(),
        model_cache_path=tmp_path / "missing.task",
        native_camera_lister=lambda: fake_cams,
        native_camera_streamer=_fake_stream,
    )
    client = TestClient(app)

    resp = client.get("/api/native-cameras")
    assert resp.status_code == 200
    assert resp.json() == {"cameras": fake_cams}

    with client.websocket_connect("/ws/native-camera?device_id=desk-1") as ws:
        data = ws.receive_bytes()
        assert data == fake_jpeg


def test_native_camera_invalid_endpoint_returns_error() -> None:
    app = create_app(decoder=_FakeNeuralDecoder())
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        _ = ws.receive_json()
        ws.send_json({"type": "calibrate", "f_xy": [0.3, 0.5], "j_xy": [0.7, 0.5]})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "Unknown message type" in err["error"]
