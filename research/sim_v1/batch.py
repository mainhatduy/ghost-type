"""Deterministic, resumable generation. Only the parent publishes the complete manifest."""

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from research.sim_v1.dataset import (
    export_episode,
    generate_episode,
    read_episode,
    replay,
    write_json,
)
from research.sim_v1.keyboard import VOCAB_TOKENS, apply_backspaces
from research.sim_v1.persona import STYLE_BUCKETS, sample_persona

# Original prompts. Hold out whole templates between splits, including the idle case
# only as a motion negative rather than a text evaluation item.
PROMPTS = {
    "train": (
        "hello",
        "zip my blue jacket.",
        "don't forget the tea!",
        "quick, fix the van.",
        "where's my order?",
        "a slow breeze",
        "pick a sun-dried fig.",
        "look away",
        "jump over the box!",
        "this is fun.",
        "make a wish",
        "meet me by the quay.",
        "change the key",
        "it's time to go!",
        "us or them?",
        "up and down",
    ),
    "val": (
        "we're back!",
        "six little mice",
        "a half-open door",
        "who is it?",
        "please, stay.",
        "sunsets in june",
        "turn left.",
        "watch out!",
        "never too late",
        "check my map.",
    ),
    "test": (
        "hey, look!",
        "will it snow?",
        "five red fish",
        "the quiet path",
        "that's enough.",
        "move the box",
        "a well-lit room",
        "jazz at noon",
        "easy does it.",
        "one last try!",
    ),
}


def validate_episode(meta, a):
    n = meta["num_frames"]
    world = a["world_xyz_m"]
    present = a["hand_present"]
    if (
        world.shape != (n, 2, 21, 3)
        or world.dtype != np.float32
        or not np.isfinite(world).all()
        or a["landmarks"].shape != world.shape
        or a["landmarks"].dtype != np.float32
        or np.isinf(a["landmarks"]).any()
        or present.shape != (n, 2)
        or present.dtype != bool
        or a["ideal_xy"].shape != (n, 2, 21, 2)
        or not np.isfinite(a["ideal_xy"]).all()
        or a["swapped"].shape != (n,)
        or a["frame_captured"].shape != (n,)
        or present[~a["frame_captured"]].any()
        or n <= 0
        or meta["fps"] != 60
        or not np.array_equal(a["timestamps"], np.arange(n) / 60)
    ):
        raise ValueError("Inconsistent frame arrays")
    recipe = meta["recipe"]
    if (
        recipe["persona"]["persona_id"] != meta["persona_id"]
        or recipe["persona"]["active_fingers"] != meta["active_fingers"]
        or recipe["persona"]["style_bucket"] != meta["style_bucket"]
        or recipe["split"] != meta["split"]
        or recipe["seed"] != meta["seed"]
    ):
        raise ValueError("Inconsistent recipe")
    if np.any(world[:, 1, 0, 0] - world[:, 0, 0, 0] < recipe["persona"]["palm_width"] - 1e-6):
        raise ValueError("Wrist separation violated")
    events = meta["key_events"]
    previous = -1
    released = {}
    for i, e in enumerate(events):
        f = e["finger_id"]
        press = e["frame_press"]
        if not (
            e["event_id"] == i
            and 0 <= f < 10
            and meta["active_fingers"][f]
            and e["token"] in VOCAB_TOKENS
            and released.get(f, -1) < press
            and previous < press <= e["frame_peak"] <= e["frame_release"] < n
            and press < e["frame_release"]
        ):
            raise ValueError(f"Invalid keystroke {i}")
        previous = press
        released[f] = e["frame_release"]
    if (
        apply_backspaces([e["token"] for e in events]) != meta["text"]
        or meta["text"] != meta["target"]
    ):
        raise ValueError("Text mismatch")


def _jobs(config):
    count = config["personas"]
    for i in range(count):
        split = config["splits"][f"persona_{i:04d}"]
        for j in range(config["episodes"]):
            yield i, j, split


def _job(args):
    root, config, (i, j, split) = args
    name = f"persona_{i:04d}_ep{j:04d}"
    path = root / split / (name + ".json")
    pid = f"persona_{i:04d}"
    seed = int(np.random.SeedSequence([config["seed"], i, j, 1]).generate_state(1)[0])
    style = STYLE_BUCKETS[i % len(STYLE_BUCKETS)]
    phrases = PROMPTS[split]
    text = "" if j % 10 == 9 else phrases[(j + i * 3) % len(phrases)]
    if path.exists():
        try:
            meta, arrays = read_episode(path)
            validate_episode(meta, arrays)
            if (
                meta["seed"],
                meta["persona_id"],
                meta["text"],
                meta["split"],
                meta["style_bucket"],
            ) == (seed, pid, text, split, style):
                return False
        except (OSError, ValueError, KeyError):
            pass
    rng = np.random.default_rng([config["seed"], i, 0])
    person = sample_persona(pid, rng, style)
    blend = (0.0, 1.0, float(rng.uniform(0.15, 0.85)))[(i // 5) % 3]
    shift = 0.0 if j % 3 == 0 and text else (0.05 if (i + j) % 2 == 0 else -0.05)
    ep = generate_episode(person, text, seed, split, config["noise"], blend=blend, shift=shift)
    export_episode(ep, root, name)
    return True


def audit(root: Path, config=None, *, check_replay=False):
    config = config or json.loads((root / "run.json").read_text())
    seen = {}
    personas = {}
    sentences = {}
    counts = Counter()
    styles = Counter()
    keys = Counter()
    modes = Counter()
    frames = size = missing = idle = 0
    entries = []
    for i, j, split in _jobs(config):
        name = f"persona_{i:04d}_ep{j:04d}"
        path = root / split / (name + ".json")
        meta, a = read_episode(path)
        validate_episode(meta, a)
        if check_replay:
            ep = replay(meta["recipe"])
            for channel in (
                "world_xyz_m",
                "landmarks",
                "hand_present",
                "swapped",
                "frame_captured",
            ):
                if not np.array_equal(getattr(ep, channel), a[channel], equal_nan=True):
                    raise ValueError(f"Replay mismatch {channel}: {name}")
            if [asdict(e) for e in ep.key_events] != meta["key_events"]:
                raise ValueError(f"Event replay mismatch: {name}")
        pid = meta["persona_id"]
        if (
            meta["split"] != split
            or pid != f"persona_{i:04d}"
            or seen.setdefault(pid, split) != split
        ):
            raise ValueError(f"Split leak: {name}")
        person = meta["recipe"]["persona"]
        if personas.setdefault(pid, person) != person:
            raise ValueError(f"Persona changed in {name}")
        if meta["text"] and sentences.setdefault(meta["text"], split) != split:
            raise ValueError(f"Repeated prompt between splits: {name}")
        frames += meta["num_frames"]
        size += path.stat().st_size + path.with_suffix(".npz").stat().st_size
        missing += int((~a["hand_present"]).any(axis=1).sum())
        counts[split] += 1
        styles[split + "/" + meta["style_bucket"]] += 1
        keys.update(e["token"] for e in meta["key_events"])
        blend = meta["recipe"]["blend"]
        modes["surface" if blend == 0 else "curl" if blend == 1 else "mixed"] += 1
        idle += int(not meta["key_events"])
        entries.append(
            dict(
                episode_id=name,
                persona_id=pid,
                style_bucket=meta["style_bucket"],
                split=split,
                npz=f"{split}/{name}.npz",
                json=f"{split}/{name}.json",
            )
        )
    report = dict(
        episodes=len(entries),
        unique_prompts=len(sentences),
        keystrokes=sum(keys.values()),
        rejected=config["personas"] * config["episodes"] - len(entries),
        personas=len(seen),
        splits=counts,
        styles=styles,
        keys=keys,
        motion=modes,
        idle=idle,
        frames=frames,
        frames_missing_hand=missing,
        bytes=size,
        bytes_per_minute=round(size * 3600 / frames),
    )
    if check_replay:
        report["replayed"] = len(entries)
    return entries, report


def build(root, count, episodes, seed, noise, workers):
    if min(count, episodes, workers) < 1:
        raise ValueError("All counts must be positive")
    n_val = max(1, round(count * 0.15)) if count >= 3 else 0
    splits = {
        f"persona_{i:04d}": "train"
        if i < count - 2 * n_val
        else "val"
        if i < count - n_val
        else "test"
        for i in range(count)
    }
    config = dict(
        schema=2, personas=count, episodes=episodes, seed=seed, noise=noise, splits=splits
    )
    lock = root / "run.json"
    if lock.exists():
        if json.loads(lock.read_text()) != config:
            raise ValueError("Dataset settings locked. Choose a new output directory.")
    elif root.exists() and any(root.iterdir()):
        raise ValueError("Choose an empty dataset directory")
    else:
        write_json(lock, config)
    started = time.perf_counter()
    jobs = ((root, config, job) for job in _jobs(config))
    if workers == 1:
        generated = sum(map(_job, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            generated = sum(pool.map(_job, jobs, chunksize=4))
    seconds = time.perf_counter() - started
    manifest, report = audit(root, config)
    write_json(root / "manifest.json", manifest)
    if generated or not (root / "report.json").exists():
        report.update(
            generated=generated, seconds=seconds, eps=generated / seconds, workers=workers
        )
        write_json(root / "report.json", report)
    return manifest
