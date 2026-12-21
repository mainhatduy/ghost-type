"""The full actor tests run only when the optional research cache is installed."""

from dataclasses import replace

import numpy as np
import pytest

from research.sim_v1.__main__ import from_request
from research.sim_v1.batch import validate_episode
from research.sim_v1.dataset import export_episode, read_episode, replay
from research.typing_motion.synthesis import ROOT, fixed_lengths, library, vectors

captured = pytest.mark.skipif(
    not (ROOT / "221357.npz").exists(), reason="optional How We Type cache"
)


def test_vector_reconstruction():
    points = np.random.default_rng(1).normal(size=(10, 2, 21, 3))
    lengths = np.linalg.norm(vectors(points), axis=-1)
    np.testing.assert_allclose(fixed_lengths(points, lengths), points, atol=1e-12)
    rigid = fixed_lengths(points, lengths[0])
    assert np.ptp(np.linalg.norm(vectors(rigid), axis=-1), axis=0).max() < 1e-12


def test_bad_source():
    with pytest.raises(ValueError):
        library("../xyz")


@captured
@pytest.mark.parametrize("style", [2, 4, 6, 8, 10])
def test_motion_export(style, tmp_path):
    ep = from_request(dict(text="hello, we can type!", motion="221357", style=f"{style}-finger"))
    npz, path = export_episode(ep, tmp_path, "hand")
    meta, arrays = read_episode(path)
    validate_episode(meta, arrays)
    assert meta["split"] == npz.parent.name == "research"
    assert "CC BY-NC 4.0" in str(arrays["credit"])
    assert len(ep.recipe["reference"]["windows"]) == len(ep.key_events)
    assert np.ptp(np.linalg.norm(vectors(ep.world_xyz_m), axis=-1), axis=0).max() < 1e-6
    rec = replay(meta["recipe"])
    np.testing.assert_array_equal(rec.world_xyz_m, ep.world_xyz_m)
    assert rec.key_events == ep.key_events
    with pytest.raises(ValueError):
        export_episode(replace(ep, split="train"), tmp_path, "bad")


@captured
def test_air_motion_and_event_edit():
    cfg = dict(text="hello world", seed=17, motion="221357", wpm=78)
    surface = from_request(dict(cfg, blend=0))
    air = from_request(dict(cfg, blend=1))
    assert air.key_events == surface.key_events
    assert np.min(air.world_xyz_m[:, :, 0, 2] - surface.world_xyz_m[:, :, 0, 2]) > 0.05
    hand = air.world_xyz_m[:, 0]
    palm = np.cross(hand[:, 5] - hand[:, 0], hand[:, 17] - hand[:, 0])
    normal = palm / np.linalg.norm(palm, axis=-1, keepdims=True)
    assert np.max(np.ptp(normal, axis=0)) > 0.04
    changed = from_request(dict(cfg, blend=1, edits={"3": {"finger_id": 7}}))
    assert changed.key_events[3].finger_id == 7
    assert changed.key_events[:3] == air.key_events[:3]
    assert all(
        e.token == t["source_token"]
        for e, t in zip(air.key_events, air.recipe["reference"]["windows"], strict=True)
    )
    assert not from_request(dict(cfg, text="")).key_events
