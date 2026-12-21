"""Unit and integration tests for the MacBook Desk View webcam PoC."""

from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncIterator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from poc.desk_view.calibration import HOME_F_PITCH, HOME_J_PITCH, KeyboardCalibration
from poc.desk_view.decoder import DeskViewGeometricDecoder
from poc.desk_view.native_camera import read_length_prefixed_frame
from poc.desk_view.server import create_app
from research.sim_v1.hand_model import (
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    PINKY_MCP,
    THUMB_CMC,
    THUMB_TIP,
    WRIST,
)


def _make_hand(
    *,
    tip_xy: tuple[float, float] = (0.4, 0.5),
    wrist_xy: tuple[float, float] = (0.4, 0.7),
    palm_scale: float = 0.12,
    flex_ratio: float = 1.0,
    tip_z: float = 0.0,
    palm_z: float = 0.0,
    thumb_xy: tuple[float, float] | None = None,
    thumb_flex_ratio: float = 1.0,
    thumb_z: float = 0.0,
) -> list[dict[str, float]]:
    """Build a synthetic 21-landmark hand centered around a given index fingertip."""
    wx, wy = wrist_xy
    lm = [{"x": wx, "y": wy - 0.05, "z": palm_z} for _ in range(21)]
    lm[WRIST] = {"x": wx, "y": wy, "z": palm_z}
    lm[INDEX_MCP] = {"x": wx - 0.02, "y": wy - palm_scale, "z": palm_z}
    lm[MIDDLE_MCP] = {"x": wx, "y": wy - palm_scale, "z": palm_z}
    lm[PINKY_MCP] = {"x": wx + 0.04, "y": wy - palm_scale, "z": palm_z}

    # Index fingertip placed relative to INDEX_MCP so MCP->TIP / palm_scale == flex_ratio
    ix, iy = tip_xy
    lm[INDEX_MCP] = {"x": ix, "y": iy + palm_scale * flex_ratio, "z": palm_z}
    lm[INDEX_TIP] = {"x": ix, "y": iy, "z": tip_z}

    # Thumb fingertip (DIGIT_JOINTS maps THUMB_TIP -> THUMB_CMC as base joint)
    tx, ty = thumb_xy if thumb_xy is not None else (wx - 0.06, wy - 0.04)
    lm[THUMB_CMC] = {"x": tx, "y": ty + palm_scale * thumb_flex_ratio, "z": palm_z}
    lm[THUMB_TIP] = {"x": tx, "y": ty, "z": thumb_z}
    return lm


def test_default_calibration_and_bounds() -> None:
    cal = KeyboardCalibration.default()
    fx, fy = cal.keyboard_to_world(*HOME_F_PITCH)
    jx, jy = cal.keyboard_to_world(*HOME_J_PITCH)
    assert cal.locate_key(fx, fy) == "f"
    assert cal.locate_key(jx, jy) == "j"
    assert cal.locate_key(-0.5, 0.5) is None
    assert cal.locate_key(float("nan"), 0.5) is None

    overlay = cal.export_overlay()
    tokens = {k["token"] for k in overlay["keys"]}
    for ch in "abcdefghijklmnopqrstuvwxyz,.":
        assert ch in tokens
    assert "space" in tokens
    assert "backspace" in tokens
    assert len(overlay["bounds"]) == 4


def test_rotated_and_scaled_fj_calibration() -> None:
    ar = 16.0 / 9.0
    true_angle = math.radians(18.0)
    true_pitch = 0.09
    true_cal = KeyboardCalibration(
        center_x=0.52,
        center_y=0.55,
        angle=true_angle,
        pitch=true_pitch,
        calibrated=True,
        aspect_ratio=ar,
    )
    f_xy = true_cal.keyboard_to_world(*HOME_F_PITCH)
    j_xy = true_cal.keyboard_to_world(*HOME_J_PITCH)

    recovered = KeyboardCalibration.from_home_keys(f_xy, j_xy, aspect_ratio=ar)
    assert recovered.calibrated is True
    assert recovered.aspect_ratio == pytest.approx(ar, abs=1e-5)
    assert recovered.pitch == pytest.approx(true_pitch, abs=1e-5)
    assert recovered.angle == pytest.approx(true_angle, abs=1e-5)
    assert recovered.center_x == pytest.approx(true_cal.center_x, abs=1e-5)
    assert recovered.center_y == pytest.approx(true_cal.center_y, abs=1e-5)
    assert recovered.locate_key(*f_xy) == "f"
    assert recovered.locate_key(*j_xy) == "j"

    # Verify rotated 16:9 key polygons are square and orthogonal in pixel space (1280x720).
    w_px, h_px = 1280.0, 720.0
    overlay = recovered.export_overlay()
    f_key = next(k for k in overlay["keys"] if k["token"] == "f")
    pts = [(nx * w_px, ny * h_px) for nx, ny in f_key["polygon"]]
    edge_lens = [
        math.hypot(pts[(i + 1) % 4][0] - pts[i][0], pts[(i + 1) % 4][1] - pts[i][1])
        for i in range(4)
    ]
    for length in edge_lens:
        assert length == pytest.approx(edge_lens[0], rel=0.01)
    v0 = (pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
    v1 = (pts[2][0] - pts[1][0], pts[2][1] - pts[1][1])
    dot = v0[0] * v1[0] + v0[1] * v1[1]
    assert abs(dot) / (edge_lens[0] * edge_lens[1]) < 0.01


def test_tap_detection_3d_z_and_flat_2d_flexion() -> None:
    cal = KeyboardCalibration.default()
    f_xy = cal.keyboard_to_world(*HOME_F_PITCH)

    # 1. Flat z=0 2D flexion tap
    dec_2d = DeskViewGeometricDecoder(cal, sensitivity=0.6)
    h_idle = _make_hand(tip_xy=f_xy, flex_ratio=1.1, tip_z=0.0)
    h_tap = _make_hand(tip_xy=f_xy, flex_ratio=0.72, tip_z=0.0)
    assert dec_2d.decode({"timestamp_ms": 0.0, "hands": [h_idle], "handedness": ["Left"]}) == []
    events_2d = dec_2d.decode({"timestamp_ms": 40.0, "hands": [h_tap], "handedness": ["Left"]})
    assert len(events_2d) == 1
    assert events_2d[0].token == "f"

    # 2. 3D z impulse tap with unchanged 2D flexion ratio
    dec_3d = DeskViewGeometricDecoder(cal, sensitivity=0.6)
    h_z0 = _make_hand(tip_xy=f_xy, flex_ratio=1.0, tip_z=0.0)
    h_z1 = _make_hand(tip_xy=f_xy, flex_ratio=1.0, tip_z=0.04)
    assert dec_3d.decode({"timestamp_ms": 0.0, "hands": [h_z0], "handedness": ["Left"]}) == []
    events_3d = dec_3d.decode({"timestamp_ms": 40.0, "hands": [h_z1], "handedness": ["Left"]})
    assert len(events_3d) == 1
    assert events_3d[0].token == "f"


def test_cooldown_and_nan_resilience() -> None:
    cal = KeyboardCalibration.default()
    f_xy = cal.keyboard_to_world(*HOME_F_PITCH)
    dec = DeskViewGeometricDecoder(cal, sensitivity=0.7, cooldown_ms=160.0)

    # 0 hands and NaN frames should never crash
    assert dec.decode({"timestamp_ms": 0.0, "hands": []}) == []
    nan_hand = _make_hand(tip_xy=f_xy)
    nan_hand[INDEX_TIP] = {"x": float("nan"), "y": 0.5, "z": 0.0}
    assert dec.decode({"timestamp_ms": 10.0, "hands": [nan_hand]}) == []

    # First tap triggers
    h_idle = _make_hand(tip_xy=f_xy, flex_ratio=1.1)
    h_tap = _make_hand(tip_xy=f_xy, flex_ratio=0.7)
    dec.decode({"timestamp_ms": 100.0, "hands": [h_idle], "handedness": ["Left"]})
    ev1 = dec.decode({"timestamp_ms": 130.0, "hands": [h_tap], "handedness": ["Left"]})
    assert len(ev1) == 1

    # Tap inside 160 ms cooldown is suppressed
    dec.decode({"timestamp_ms": 180.0, "hands": [h_idle], "handedness": ["Left"]})
    ev2 = dec.decode({"timestamp_ms": 220.0, "hands": [h_tap], "handedness": ["Left"]})
    assert ev2 == []

    # Tap after cooldown succeeds
    dec.decode({"timestamp_ms": 280.0, "hands": [h_idle], "handedness": ["Left"]})
    ev3 = dec.decode({"timestamp_ms": 320.0, "hands": [h_tap], "handedness": ["Left"]})
    assert len(ev3) == 1


def test_end_to_end_word_typing_space_and_backspace() -> None:
    cal = KeyboardCalibration.default()
    dec = DeskViewGeometricDecoder(cal, sensitivity=0.7, cooldown_ms=100.0)
    t = 0.0

    def tap_at(token_xy: tuple[float, float], *, thumb: bool = False) -> None:
        nonlocal t
        if thumb:
            idle = _make_hand(thumb_xy=token_xy, thumb_flex_ratio=1.1)
            down = _make_hand(thumb_xy=token_xy, thumb_flex_ratio=0.7)
        else:
            idle = _make_hand(tip_xy=token_xy, flex_ratio=1.1)
            down = _make_hand(tip_xy=token_xy, flex_ratio=0.7)
        t += 120.0
        dec.decode({"timestamp_ms": t, "hands": [idle], "handedness": ["Right"]})
        t += 30.0
        dec.decode({"timestamp_ms": t, "hands": [down], "handedness": ["Right"]})

    tap_at(cal.keyboard_to_world(0.75, 0.0))  # h
    tap_at(cal.keyboard_to_world(2.5, -1.0))  # i
    tap_at(cal.keyboard_to_world(0.0, 2.0), thumb=True)  # space (thumb lower zone)
    tap_at(cal.keyboard_to_world(-1.25, 0.0))  # f
    tap_at(cal.keyboard_to_world(6.0, -2.0))  # backspace (top-right zone)
    tap_at(cal.keyboard_to_world(1.75, 0.0))  # j

    assert dec.text == "hi j"


def test_multiframe_gradual_tap_and_hold_no_retrigger() -> None:
    cal = KeyboardCalibration.default()
    f_xy = cal.keyboard_to_world(*HOME_F_PITCH)
    # At sensitivity 0.55, threshold is 0.24 - 0.18 * 0.55 = 0.141.
    dec = DeskViewGeometricDecoder(cal, sensitivity=0.55, cooldown_ms=160.0)

    # 5 frames over ~80 ms (16 ms apart): each single-frame delta is 0.05 (< 0.141),
    # but total rolling-window drop reaches 0.25 (>= 0.141).
    ratios = [1.10, 1.05, 1.00, 0.95, 0.90, 0.85]
    all_events = []
    for idx, r in enumerate(ratios):
        hand = _make_hand(tip_xy=f_xy, flex_ratio=r)
        all_events.extend(
            dec.decode({"timestamp_ms": idx * 16.0, "hands": [hand], "handedness": ["Left"]})
        )
    assert len(all_events) == 1
    assert all_events[0].token == "f"

    # Keep finger held down well past the 160 ms cooldown -> must NOT re-trigger.
    held = _make_hand(tip_xy=f_xy, flex_ratio=0.85)
    for ts in (120.0, 200.0, 280.0, 360.0, 440.0):
        ev = dec.decode({"timestamp_ms": ts, "hands": [held], "handedness": ["Left"]})
        assert ev == []

    # Lift finger back up (rebound), then tap again -> must trigger cleanly.
    lifted = _make_hand(tip_xy=f_xy, flex_ratio=1.10)
    assert dec.decode({"timestamp_ms": 480.0, "hands": [lifted], "handedness": ["Left"]}) == []
    tapped_again = dec.decode({"timestamp_ms": 510.0, "hands": [held], "handedness": ["Left"]})
    assert len(tapped_again) == 1
    assert tapped_again[0].token == "f"


def test_server_http_ws_and_offline_model_error(tmp_path: Path) -> None:
    missing_model = tmp_path / "hand_landmarker.task"
    app = create_app(model_cache_path=missing_model)
    client = TestClient(app)

    # GET / returns 200 HTML
    res = client.get("/")
    assert res.status_code == 200
    assert "GhostType" in res.text

    # Offline model fetch returns clear JSON error (502)
    with patch("poc.desk_view.server._download_model", side_effect=OSError("offline")):
        asset_res = client.get("/assets/hand_landmarker.task")
    assert asset_res.status_code == 502
    assert "error" in asset_res.json()

    # Cached model file serves cleanly
    missing_model.write_bytes(b"fake-model-bytes")
    cached_res = client.get("/assets/hand_landmarker.task")
    assert cached_res.status_code == 200
    assert cached_res.content == b"fake-model-bytes"

    # WebSocket /ws flows: state, config, calibrate, frame, clear
    cal = KeyboardCalibration.default()
    f_xy = list(cal.keyboard_to_world(*HOME_F_PITCH))
    j_xy = list(cal.keyboard_to_world(*HOME_J_PITCH))

    with client.websocket_connect("/ws") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "state"
        assert "overlay" in init_msg

        ws.send_json({"type": "config", "config": {"sensitivity": 0.75}})
        cfg_msg = ws.receive_json()
        assert cfg_msg["type"] == "state"
        assert cfg_msg["config"]["sensitivity"] == pytest.approx(0.75)

        ws.send_json({"type": "calibrate", "f_xy": f_xy, "j_xy": j_xy})
        cal_msg = ws.receive_json()
        assert cal_msg["type"] == "state"
        assert cal_msg["calibrated"] is True

        h_idle = _make_hand(tip_xy=(f_xy[0], f_xy[1]), flex_ratio=1.1)
        h_tap = _make_hand(tip_xy=(f_xy[0], f_xy[1]), flex_ratio=0.7)
        ws.send_json({"type": "frame", "timestamp_ms": 0.0, "hands": [h_idle]})
        assert ws.receive_json()["type"] == "update"

        ws.send_json({"type": "frame", "timestamp_ms": 30.0, "hands": [h_tap]})
        upd = ws.receive_json()
        assert upd["type"] == "update"
        assert upd["text"] == "f"
        assert upd["taps"][0]["token"] == "f"

        ws.send_json({"type": "clear"})
        clr_msg = ws.receive_json()
        assert clr_msg["type"] == "state"
        assert clr_msg["text"] == ""


def test_native_cameras_api_and_websocket(tmp_path: Path) -> None:
    expected_cameras = [{"id": "desk-cam-1", "name": "MacBook Pro Desk View Camera"}]
    seen_device_ids: list[str | None] = []
    closed_flags: list[bool] = []

    async def fake_streamer(device_id: str | None) -> AsyncIterator[bytes]:
        seen_device_ids.append(device_id)
        try:
            yield b"\xff\xd8\xff\xe0frame1"
            yield b"\xff\xd8\xff\xe0frame2"
        finally:
            closed_flags.append(True)

    app = create_app(
        model_cache_path=tmp_path / "hand_landmarker.task",
        native_camera_lister=lambda: expected_cameras,
        native_camera_streamer=fake_streamer,
    )
    client = TestClient(app)

    res = client.get("/api/native-cameras")
    assert res.status_code == 200
    assert res.json() == {"cameras": expected_cameras}

    with client.websocket_connect("/ws/native-camera?device_id=desk-cam-1") as ws:
        assert ws.receive_bytes() == b"\xff\xd8\xff\xe0frame1"
        assert ws.receive_bytes() == b"\xff\xd8\xff\xe0frame2"

    assert seen_device_ids == ["desk-cam-1"]
    assert closed_flags == [True]


def test_native_camera_websocket_reports_error(tmp_path: Path) -> None:
    async def failing_streamer(device_id: str | None) -> AsyncIterator[bytes]:
        del device_id
        raise RuntimeError("Camera permission denied")
        yield b""  # pragma: no cover

    app = create_app(
        model_cache_path=tmp_path / "hand_landmarker.task",
        native_camera_lister=lambda: [],
        native_camera_streamer=failing_streamer,
    )
    client = TestClient(app)

    with client.websocket_connect("/ws/native-camera") as ws:
        msg = ws.receive_json()
        assert msg == {"type": "error", "error": "Camera permission denied"}


def test_read_length_prefixed_frame_cases() -> None:
    async def _run() -> None:
        # Valid multi-frame stream followed by clean EOF.
        reader = asyncio.StreamReader()
        f1 = b"jpeg-one"
        f2 = b"jpeg-two-longer"
        reader.feed_data(struct.pack(">I", len(f1)) + f1)
        reader.feed_data(struct.pack(">I", len(f2)) + f2)
        reader.feed_eof()

        assert await read_length_prefixed_frame(reader) == f1
        assert await read_length_prefixed_frame(reader) == f2
        assert await read_length_prefixed_frame(reader) is None

        # Oversized frame raises RuntimeError.
        oversized = asyncio.StreamReader()
        oversized.feed_data(struct.pack(">I", 2048))
        oversized.feed_eof()
        with pytest.raises(RuntimeError, match="exceeds max"):
            await read_length_prefixed_frame(oversized, max_frame_bytes=1024)

    asyncio.run(_run())
