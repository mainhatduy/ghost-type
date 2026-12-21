"""Whole-hand motion matching for noncommercial research. Units are metres and frames."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from research.sim_v1.keyboard import VirtualKeyboard
from research.sim_v1.persona import finger_to_hand_digit
from research.typing_motion.import_hwt import CREDIT

ROOT = Path(__file__).resolve().parents[2] / "outputs/reference"
TIPS = np.arange(4, 21, 4)


def vectors(points):
    chains = points[..., 1:, :].reshape(*points.shape[:-2], 5, 4, 3)
    base = np.broadcast_to(points[..., None, :1, :], chains[..., :1, :].shape)
    return np.diff(chains, prepend=base, axis=-2)


def fixed_lengths(points, lengths):
    """Forward reconstruction from interpolated directions, never independent joint offsets."""
    v = vectors(points)
    v *= lengths[..., None] / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    joints = np.cumsum(v, axis=-2).reshape(*points.shape[:-2], 20, 3)
    return np.concatenate((points[..., :1, :], points[..., :1, :] + joints), axis=-2)


@lru_cache(maxsize=2)
def library(uid):
    if not isinstance(uid, str) or len(uid) != 6 or not uid.isascii() or not uid.isdigit():
        raise ValueError("Expected a six-digit How We Type participant ID")
    path = ROOT / f"{uid}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing capture. Run python -m research.typing_motion.import_hwt {uid}"
        )
    with np.load(path, allow_pickle=False) as data:
        a = dict(data)
    world = a["world"]
    a["lengths"] = np.median(np.linalg.norm(vectors(world[::4]), axis=-1), axis=0)
    f = a["finger"]
    hands = f // 5
    tips = TIPS[np.where(hands == 0, 4 - f, f - 5)]
    # Keyboard timestamps have quantisation and latency. Look for bottom of stroke nearby.
    window = (a["frame"][:, None] + np.arange(-12, 6)).clip(0, len(world) - 1)
    z = world[window, hands[:, None], tips[:, None], 2]
    a["peak"] = window[np.arange(len(f)), np.argmin(z, axis=1)]
    a["tip"] = world[a["peak"], hands, tips]
    a["ok"] = a["valid"][window, hands[:, None], tips[:, None]].all(1)
    a["ok"] &= a["valid"][window, hands[:, None]].mean((1, 2)) > 0.94
    a["bounds"] = np.full((len(f), 2), 48.0)
    a["neighbor"] = np.full((len(f), 2), -1)
    for h in range(2):
        ix = np.flatnonzero(hands == h)
        gaps = np.diff(a["peak"][ix])
        for side, index in enumerate((ix[1:], ix[:-1])):
            a["bounds"][index, side] = np.clip(0.72 * gaps, 8, 48)
            a["neighbor"][index, side] = np.where(gaps < 120, ix[:-1] if side == 0 else ix[1:], -1)
    return a


def schedule(a, plan, persona, keyboard, rng, edits):
    """Use observed fingering and sample inter-key times by transition type."""
    from research.sim_v1.dataset import KeyEvent

    if any(i < 0 or i >= len(plan) for i in edits):
        raise ValueError("Unknown event index")
    source = a["finger"]
    active = np.asarray(persona.active_fingers)
    fingers = []
    for i, k in enumerate(plan):
        hits = source[(a["token"] == k.token) & active[source] & a["ok"]]
        f = int(rng.choice(hits)) if len(hits) else k.finger_id
        f = edits.get(i, {}).get("finger_id", f)
        if f not in range(10) or not active[f]:
            raise ValueError(f"Invalid or inactive finger at event {i}")
        fingers.append(f)
    dt = np.diff(a["frame"])
    good = (np.diff(a["phrase"]) == 0) & (dt >= 8) & (dt <= 145)
    same = source[1:] == source[:-1]
    within = source[1:] // 5 == source[:-1] // 5
    gaps = []
    for i in range(1, len(plan)):
        left, right = fingers[i - 1 : i + 1]
        mask = good & (same == (left == right)) & (within == (left // 5 == right // 5))
        pair = (a["token"][:-1] == plan[i - 1].token) & (a["token"][1:] == plan[i].token)
        if (mask & pair).sum() >= 3:
            mask &= pair
        gaps.append(rng.choice(dt[mask if mask.any() else good]))
    times = (
        np.r_[0, np.cumsum(gaps)] * 720 / (persona.wpm * max(np.mean(gaps) if gaps else 1, 1)) + 15
    )
    events = []
    released = {}
    last = -1
    for i, (k, f) in enumerate(zip(plan, fingers, strict=True)):
        earliest = max(last + 1, released.get(f, -2) + 2)
        press = edits.get(i, {}).get("frame_press", max(earliest, round(float(times[i]))))
        if press < earliest:
            raise ValueError(f"Event {i} needs Blender frame {earliest + 1} or later")
        xy = keyboard.key_world_pos(
            k.token, t=press / 60, finger_x_hint=(-0.018 if f < 5 else 0.018)
        )
        rx, ry = keyboard.world_to_rel(xy[:2], t=press / 60)
        events.append(KeyEvent(press, press + 3, k.token, f, rx, ry, i, press + 1))
        released[f] = press + 3
        last = press
    return events


def candidates(a, events, i, rng):
    """Match a whole hand by digit, key, neighbouring strokes and transition geometry."""
    e = events[i]
    h, d = finger_to_hand_digit(e.finger_id)
    match = (a["finger"] == e.finger_id) & a["ok"]
    mirror = not match.any()
    if mirror:
        match = (a["finger"] == 9 - e.finger_id) & a["ok"]
    if not match.any():
        raise ValueError(f"No capture for digit {d}. Select another participant or finger.")
    exact = match & (a["token"] == e.token)
    ids = np.flatnonzero(exact if exact.any() else match)
    side = 1 - h if mirror else h
    sign = np.array([-1 if mirror else 1, 1, 1])
    tip = a["tip"][ids] * sign
    goal = VirtualKeyboard.canonical_xy(e.token)
    delta = goal - tip[:, :2]
    if e.token == "space":
        delta[:, 0] = np.clip(tip[:, 0], -0.046, 0.046) - tip[:, 0]
    cost = np.linalg.norm(delta, axis=1) / 0.018 + rng.uniform(0, 0.22, len(ids))
    for j, n in enumerate([i - 1, i + 1]):
        if not 0 <= n < len(events):
            continue
        other = events[n]
        nb = a["neighbor"][ids, j]
        gap = abs(e.frame_peak - other.frame_peak)
        cost += 0.5 * abs(np.minimum(gap, 16) - a["bounds"][ids, j] / 3) / 12
        if gap < 22:
            cost += np.where(
                nb < 0,
                1.1,
                0.8 * (a["token"][nb] != other.token) + 0.8 * (a["finger"][nb] != other.finger_id),
            )
    order = np.argsort(cost)[:12]
    ids = ids[order]
    # Keep landing scatter while compensating different keyboard layouts and finger choices.
    offset = np.zeros((len(ids), 3))
    offset[:, :2] = delta[order] * (0.32 if exact.any() and not mirror else 0.94)
    return ids, side, sign, offset, cost[order]


def sequence(a, events, rng):
    """Viterbi path across candidate windows, penalising discontinuities at the seam."""
    choices = []
    links = []
    prev = np.empty(0)
    for i in range(len(events)):
        c = candidates(a, events, i, rng)
        cost = c[-1].copy()
        if i:
            p = choices[-1]
            gap = events[i].frame_peak - events[i - 1].frame_peak

            def pose(window, side, gap=gap):
                ids, h, sign, offset, _ = window
                step = np.minimum(a["bounds"][ids, side], max(gap * 2, 1)).astype(int)
                t = a["peak"][ids] + (step if side else -step)
                return a["world"][t.clip(0, len(a["world"]) - 1), h] * sign + offset[:, None]

            diff = pose(p, 1)[:, None] - pose(c, 0)[None]
            penalty = np.sqrt(np.mean(np.sum(diff**2, axis=-1), axis=-1)) / 0.010
            transition = prev[:, None] + penalty * np.clip(12 / max(gap, 1), 0.45, 2)
            links.append(transition.argmin(0))
            cost += transition.min(0)
        choices.append(c)
        prev = cost
    best = int(prev.argmin())
    path = [best]
    for link in reversed(links):
        best = link[best]
        path.append(best)
    return [
        (int(c[0][i]), c[1], c[2], c[3][i]) for c, i in zip(choices, reversed(path), strict=True)
    ]


def hand_track(a, events, h, n, rng, trace):
    times = np.arange(n)
    if not events:
        # Sample a quiet interval where this hand does not strike.
        ix = a["frame"][a["finger"] // 5 == h]
        gaps = np.diff(ix)
        pick = int(np.argmax(np.minimum(gaps, 4 * n)))
        t = np.linspace(ix[pick] + 12, ix[pick + 1] - 12, n).astype(int)
        return a["world"][t, h].copy()
    track = np.zeros((n, 21, 3))
    peaks = np.array([e.frame_peak for e in events])
    for i, (index, side, sign, offset) in enumerate(sequence(a, events, rng)):
        trace.append(
            dict(
                event=events[i].event_id,
                source_index=index,
                source_frame=int(a["peak"][index]),
                source_token=str(a["token"][index]),
                mirrored=side != h,
                offset_mm=(1000 * offset).round(3).tolist(),
            )
        )
        start = peaks[i - 1] if i else 0
        stop = peaks[i + 1] + 1 if i + 1 < len(peaks) else n
        delta = times[start:stop] - peaks[i]
        bound = a["bounds"][index, (delta > 0).astype(int)]
        t = a["peak"][index] + bound * np.tanh(4 * delta / bound)
        t = t.clip(0, len(a["world"]) - 2)
        j = t.astype(int)
        frag = a["world"][j, side] + (t - j)[:, None, None] * (
            a["world"][j + 1, side] - a["world"][j, side]
        )
        # Cosine cross-fade is stationary at each measured peak.
        span = np.where(delta < 0, peaks[i] - start, stop - 1 - peaks[i])
        weight = 0.5 + 0.5 * np.cos(np.pi * delta / np.maximum(span, 1))
        if i == 0:
            weight[delta <= 0] = 1
        if i == len(peaks) - 1:
            weight[delta >= 0] = 1
        track[start:stop] += weight[:, None, None] * (frag * sign + offset)
    return track


def synthesize(a, events, n, persona, seed, blend=0, shift=0):
    trace = []
    rng = np.random.default_rng([seed, 43])
    world = np.stack(
        [
            hand_track(a, [e for e in events if e.finger_id // 5 == h], h, n, rng, trace)
            for h in (0, 1)
        ],
        axis=1,
    )
    world = gaussian_filter1d(world, 0.78, axis=0, mode="nearest")
    time = np.arange(n) / 60
    # Air adaptation is a hypothesis. Rotate the distal chain around its local transverse
    # axis, increase hand separation and move the wrist with the rest of the palm.
    if blend:
        for e in events:
            h, d = finger_to_hand_digit(e.finger_id)
            start = 1 + 4 * d
            active = slice(max(0, e.frame_peak - 9), e.frame_peak + 10)
            hand = world[active, h]
            axis = hand[:, 5] - hand[:, 17]
            axis *= 1 if h == 0 else -1
            axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
            angle = -0.21 * blend * np.exp(-0.5 * ((60 * time[active] - e.frame_peak) / 2.7) ** 2)
            for j, strength in ((start, 0.45), (start + 1, 0.55)):
                joint = hand[:, j : j + 1]
                v = hand[:, j + 1 : start + 4] - joint
                cross = np.cross(axis[:, None], v)
                theta = angle[:, None, None] * strength
                hand[:, j + 1 : start + 4] += np.sin(theta) * cross + (
                    1 - np.cos(theta)
                ) * np.cross(axis[:, None], cross)
        world[:, :, :, 0] += blend * np.array([-0.024, 0.024])[None, :, None]
        world[:, :, :, 2] += blend * (0.06 + 0.004 * np.sin(time * 2.5))[:, None, None]
    world = fixed_lengths(world, a["lengths"])
    tr = persona.keyboard_transform
    c, s = np.cos(tr.rotation_rad), np.sin(tr.rotation_rad)
    # Scale the wrist path, keeping the skeleton itself rigid.
    world[..., :2] += world[:, :, :1, :2] * np.array([tr.scale_x - 1, tr.scale_y - 1])
    world[..., :2] = world[..., :2] @ np.array([[c, s], [-s, c]])
    world[..., 0] += (tr.tx + time * tr.drift_vx + shift * np.linspace(0, 1, n))[:, None, None]
    world[..., 1] += (tr.ty + time * tr.drift_vy)[:, None, None]
    deficit = np.maximum(persona.palm_width - (world[:, 1, 0, 0] - world[:, 0, 0, 0]), 0)
    world[..., 0] += deficit[:, None, None] * np.array([-0.5, 0.5])[None, :, None]
    return world.astype(np.float32), sorted(trace, key=lambda x: x["event"])


def generate(uid, plan, persona, seed, blend, shift, edits):
    if not 0 <= blend <= 1 or not np.isfinite(shift):
        raise ValueError("Invalid air blend or shift")
    a = library(uid)
    events = schedule(
        a,
        plan,
        persona,
        VirtualKeyboard(persona.keyboard_transform),
        np.random.default_rng([seed, 42]),
        edits or {},
    )
    n = events[-1].frame_release + 16 if events else 121
    world, trace = synthesize(a, events, n, persona, seed, blend, shift)
    return world, events, dict(source=uid, credit=CREDIT, windows=trace, algorithm="hwt-1")
