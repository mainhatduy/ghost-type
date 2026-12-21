"""Core v2 regression tests for data contracts shared by Blender and batch CLI."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from research.sim_v1.__main__ import from_request
from research.sim_v1.batch import audit, validate_episode
from research.sim_v1.dataset import export_episode, generate_dataset, read_episode, replay
from research.sim_v1.features import extract_canonical_features
from research.sim_v1.hand_model import BONE_EDGES
from research.sim_v1.noise import CameraNoiseConfig, project_points


def test_repeat_and_edit(tmp_path):
    first = from_request({"seed": 17, "text": "hello"})
    _, path = export_episode(first, tmp_path, "hello")
    m, a = read_episode(path)
    validate_episode(m, a)
    assert m["text"] == "hello" and len(m["key_events"]) == 5
    assert [ev.event_id for ev in first.key_events] == list(range(5))
    regen = replay(m["recipe"])
    np.testing.assert_array_equal(first.landmarks, regen.landmarks)
    np.testing.assert_array_equal(first.world_xyz_m, regen.world_xyz_m)
    assert first.key_events == regen.key_events
    recipe = m["recipe"]
    recipe["edits"] = {"3": {"finger_id": 7}}
    second = replay(recipe)
    assert first.key_events[:3] == second.key_events[:3]
    assert second.key_events[3].finger_id == 7
    assert not np.array_equal(second.world_xyz_m, first.world_xyz_m)
    recipe["edits"]["3"]["frame_press"] = first.key_events[3].frame_press + 1
    assert replay(recipe).key_events[3].frame_press == first.key_events[3].frame_press + 1
    recipe["edits"]["3"]["frame_press"] = 1
    with pytest.raises(ValueError, match="first feasible"):
        replay(recipe)
    with pytest.raises(ValueError, match="inactive"):
        from_request({"style": "8-finger", "edits": {"0": {"finger_id": 0}}})


@pytest.mark.parametrize("blend", [0, 0.45, 1])
def test_motion_and_text(blend):
    ep = from_request(dict(text="hek\bllo", blend=blend, shift=0.04))
    assert ep.text == "hello"
    assert [e.token for e in ep.key_events] == ["h", "e", "k", "backspace", "l", "l", "o"]
    a, b = zip(*BONE_EDGES, strict=True)
    lengths = np.linalg.norm(ep.world_xyz_m[:, :, a, :] - ep.world_xyz_m[:, :, b, :], axis=-1)
    assert np.max(np.ptp(lengths, axis=0)) < 1e-6
    no_errors = from_request(dict(blend=blend, text="hello"))
    assert len(no_errors.key_events) == 5
    if blend == 1:
        assert ep.world_xyz_m[:, :, [4, 8, 12, 16, 20], 2].min() > 0
    neg = from_request(dict(text="", shift=0.1, blend=blend))
    assert not neg.key_events
    assert neg.world_xyz_m[-1, 0, 0, 0] - neg.world_xyz_m[0, 0, 0, 0] == pytest.approx(0.1)


def test_camera_and_noise():
    cfg = CameraNoiseConfig(elevation_deg=90, fov_deg=90, camera_distance=1)
    targets = np.array([[0.0, 0.0, 0.0], [0.1, 0, 0], [0, 0, 0.2]])
    pts = project_points(targets, cfg)
    np.testing.assert_allclose(pts, [[0.5, 0.5, 0], [0.45, 0.5, 0], [0.5, 0.5, -0.1]], atol=1e-7)
    mirrored = project_points(targets, replace(cfg, mirror=True))
    np.testing.assert_allclose(pts[:, 0] + mirrored[:, 0], 1)
    ep = from_request({})
    for key, captured in (("frame_dropout_prob", True), ("skip_prob", False)):
        missing = from_request({"camera": {key: 1.0}})
        np.testing.assert_array_equal(ep.world_xyz_m, missing.world_xyz_m)
        assert ep.key_events == missing.key_events
        assert (missing.frame_captured == captured).all()
        assert not missing.hand_present.any()


def test_no_future_frames_or_gap_spikes():
    ep = from_request({"camera": {"landmark_dropout_prob": 0.1}})
    pts = ep.landmarks
    mask = ep.hand_present.copy()
    mask[5:7] = False
    whole = extract_canonical_features(pts, mask)
    assert np.isfinite(whole.stacked).all()
    assert not whole.stacked[5:7].any()
    assert not whole.vel[7].any() and not whole.acc[7:9].any()
    for stop in (1, 7, 23):
        prefix = extract_canonical_features(pts[:stop], mask[:stop])
        np.testing.assert_array_equal(whole.stacked[:stop], prefix.stacked)


def test_resume_and_parallel_equivalence(tmp_path):
    base = tmp_path / "one"
    other = tmp_path / "two"
    manifest = generate_dataset(base, 4, 2, workers=1)
    assert generate_dataset(other, 4, 2, workers=2) == manifest
    for item in manifest:
        assert (base / item["json"]).read_bytes() == (other / item["json"]).read_bytes()
    untouched = base / manifest[0]["npz"]
    modified = untouched.stat().st_mtime_ns
    broken = base / manifest[-1]["npz"]
    broken.write_bytes(b"interrupted")
    with pytest.raises(ValueError, match="mismatched"):
        audit(base)
    assert generate_dataset(base, 4, 2) == manifest
    assert untouched.stat().st_mtime_ns == modified
    assert broken.read_bytes() == (other / manifest[-1]["npz"]).read_bytes()
    with pytest.raises(ValueError, match="locked"):
        generate_dataset(base, 5, 2)


def test_legacy_input_refused(tmp_path: Path):
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"fps": 60}))
    with pytest.raises(ValueError, match="ambiguous"):
        read_episode(path)


def test_wrist_order_and_projected_occlusion():
    from research.sim_v1.noise import projected_occlusions

    ep = from_request({"text": "qaz px, aq?!", "style": "2-finger", "blend": 0, "seed": 8})
    wrists = ep.world_xyz_m[:, :, 0, 0]
    assert np.min(wrists[:, 1] - wrists[:, 0]) >= ep.recipe["persona"]["palm_width"] - 1e-6
    world = np.zeros((1, 2, 21, 3))
    world[0, 0, 8, 2] = 0.1
    camera = CameraNoiseConfig(elevation_deg=90)
    hidden = projected_occlusions(world, project_points(world, camera), camera)
    assert hidden[0, 1, 8] and not hidden[0, 0, 8]


def test_same_finger_different_rows():
    for blend in (0, 0.5, 1):
        ep = from_request(dict(text="rfv", blend=blend, seed=17))
        assert [e.finger_id for e in ep.key_events] == [3, 3, 3]
        positions = ep.world_xyz_m[[e.frame_peak for e in ep.key_events], 0, 8, :]
        assert np.all(np.diff(positions[:, 1]) < 0)
