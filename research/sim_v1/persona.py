"""Procedural TypingPersona generator and biomechanical finger-to-key planner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.sim_v1.hand_model import (
    BASE_EULER_L,
    BASE_EULER_R,
    HandSkeleton,
    _euler_xyz_to_matrix,
)
from research.sim_v1.keyboard import (
    KEY_PITCH,
    KeyboardTransform,
    VirtualKeyboard,
    char_to_token,
    neighboring_keys,
)

FINGER_NAMES: tuple[str, ...] = (
    "L_PINKY",
    "L_RING",
    "L_MIDDLE",
    "L_INDEX",
    "L_THUMB",
    "R_THUMB",
    "R_INDEX",
    "R_MIDDLE",
    "R_RING",
    "R_PINKY",
)

STYLE_BUCKETS: tuple[str, ...] = (
    "10-finger",
    "8-finger",
    "6-finger",
    "4-finger",
    "2-finger",
)

# Canonical resting (x, y) offsets per finger in canonical keyboard meters (relative to home center)
_FINGER_HOME_CANONICAL = np.array(
    [
        [-4.25 * KEY_PITCH, 0.0],  # 0: L_PINKY (a)
        [-3.25 * KEY_PITCH, 0.0],  # 1: L_RING (s)
        [-2.25 * KEY_PITCH, 0.0],  # 2: L_MIDDLE (d)
        [-1.25 * KEY_PITCH, 0.0],  # 3: L_INDEX (f)
        [-0.75 * KEY_PITCH, -2.0 * KEY_PITCH],  # 4: L_THUMB (space)
        [0.75 * KEY_PITCH, -2.0 * KEY_PITCH],  # 5: R_THUMB (space)
        [1.75 * KEY_PITCH, 0.0],  # 6: R_INDEX (j)
        [2.75 * KEY_PITCH, 0.0],  # 7: R_MIDDLE (k)
        [3.75 * KEY_PITCH, 0.0],  # 8: R_RING (l)
        [4.75 * KEY_PITCH, 0.0],  # 9: R_PINKY (;)
    ],
    dtype=np.float64,
)

# Canonical wrist resting XY positions in keyboard meters
_CANONICAL_WRIST_L = np.array([-2.5 * KEY_PITCH, -0.135], dtype=np.float64)
_CANONICAL_WRIST_R = np.array([2.5 * KEY_PITCH, -0.135], dtype=np.float64)

# Finger preference weights (lower = more preferred biomechanically)
_FINGER_BASE_COST = np.array([0.018, 0.010, 0.004, 0.002, 0.025, 0.025, 0.002, 0.004, 0.010, 0.018])

_SIX_FINGER_MASKS: tuple[tuple[bool, ...], ...] = (
    # Symmetric: middle + index + thumb on both hands
    (False, False, True, True, True, True, True, True, False, False),
    # Symmetric: ring + middle + index on both hands (no thumbs/pinkies)
    (False, True, True, True, False, False, True, True, True, False),
    # Asymmetric: L(index, middle, thumb) + R(index, middle, ring)
    (False, False, True, True, True, False, True, True, True, False),
    # Asymmetric: L(ring, middle, index) + R(thumb, index, middle)
    (False, True, True, True, False, True, True, True, False, False),
    # Asymmetric: L(index, thumb) + R(thumb, index, middle, ring)
    (False, False, False, True, True, True, True, True, True, False),
)

_FOUR_FINGER_MASKS: tuple[tuple[bool, ...], ...] = (
    (False, False, True, True, False, False, True, True, False, False),
    (False, False, False, True, True, True, True, False, False, False),
    (False, False, True, True, False, False, True, False, False, True),
)

_TWO_FINGER_MASKS: tuple[tuple[bool, ...], ...] = (
    (False, False, False, True, False, False, True, False, False, False),
    (False, False, False, False, True, True, False, False, False, False),
)


def finger_to_hand_digit(finger_id: int) -> tuple[int, int]:
    """Map global finger_id (0..9) to (hand_id 0/1, digit_id 0..4 in HandSkeleton)."""
    if not 0 <= finger_id <= 9:
        raise ValueError(f"finger_id must be in 0..9, got {finger_id}")
    if finger_id <= 4:
        # 0:L_PINKY->4, 1:L_RING->3, 2:L_MIDDLE->2, 3:L_INDEX->1, 4:L_THUMB->0
        return (0, 4 - finger_id)
    # 5:R_THUMB->0, 6:R_INDEX->1, 7:R_MIDDLE->2, 8:R_RING->3, 9:R_PINKY->4
    return (1, finger_id - 5)


# Standard QWERTY touch typing. Either thumb can hit space.
TOUCH_FINGER = {
    token: finger
    for finger, keys in enumerate(
        ("qaz!", "wsx", "edc", "rfvtgb", "", "", "yhnujm", "ik,", "ol.", "p'?-")
    )
    for token in keys
}
TOUCH_FINGER["backspace"] = 9


def sample_active_fingers(style_bucket: str, rng: np.random.Generator) -> tuple[bool, ...]:
    """Sample a 10-bool active finger mask for the given typing style bucket."""
    if style_bucket == "10-finger":
        return (True,) * 10
    if style_bucket == "8-finger":
        return (False, True, True, True, True, True, True, True, True, False)
    if style_bucket == "6-finger":
        idx = int(rng.integers(0, len(_SIX_FINGER_MASKS)))
        return _SIX_FINGER_MASKS[idx]
    if style_bucket == "4-finger":
        idx = int(rng.integers(0, len(_FOUR_FINGER_MASKS)))
        return _FOUR_FINGER_MASKS[idx]
    if style_bucket == "2-finger":
        idx = int(rng.integers(0, len(_TWO_FINGER_MASKS)))
        return _TWO_FINGER_MASKS[idx]
    raise ValueError(f"Unknown style_bucket: {style_bucket!r}")


@dataclass(frozen=True)
class TypingPersona:
    """Procedural user typing profile controlling anatomy, style, cadence, and drift."""

    persona_id: str
    style_bucket: str
    active_fingers: tuple[bool, ...]
    palm_width: float
    wpm: float
    iki_sigma: float
    rollover_ratio: float
    anticipation_sec: float
    hover_height: float
    typo_prob: float
    surface_drift_rate: float
    tap_jitter_std: float
    keyboard_transform: KeyboardTransform


def sample_persona(
    persona_id: str,
    rng: np.random.Generator,
    style_bucket: str | None = None,
) -> TypingPersona:
    """Sample a diverse, realistic TypingPersona."""
    bucket = style_bucket or str(rng.choice(STYLE_BUCKETS))
    active_fingers = sample_active_fingers(bucket, rng)
    palm_width = float(rng.uniform(0.072, 0.098))

    if bucket in ("10-finger", "8-finger"):
        wpm = float(rng.uniform(45.0, 110.0))
        rollover = float(rng.uniform(0.15, 0.55))
    elif bucket == "6-finger":
        wpm = float(rng.uniform(38.0, 88.0))
        rollover = float(rng.uniform(0.10, 0.42))
    elif bucket == "4-finger":
        wpm = float(rng.uniform(30.0, 70.0))
        rollover = float(rng.uniform(0.05, 0.28))
    else:  # 2-finger
        wpm = float(rng.uniform(25.0, 52.0))
        rollover = float(rng.uniform(0.0, 0.12))

    drift_rate = float(rng.uniform(0.0002, 0.0025))
    transform = VirtualKeyboard.sample_transform(rng, drift_rate=drift_rate)

    return TypingPersona(
        persona_id=persona_id,
        style_bucket=bucket,
        active_fingers=active_fingers,
        palm_width=palm_width,
        wpm=wpm,
        iki_sigma=float(rng.uniform(0.18, 0.40)),
        rollover_ratio=rollover,
        anticipation_sec=float(rng.uniform(0.05, 0.16)),
        hover_height=float(rng.uniform(0.025, 0.044)),
        typo_prob=float(rng.uniform(0.0, 0.05)),
        surface_drift_rate=drift_rate,
        tap_jitter_std=float(rng.uniform(0.0012, 0.0035)),
        keyboard_transform=transform,
    )


@dataclass(frozen=True)
class PlannedKeystroke:
    """A single planned keystroke with finger assignment, timing, and world targets."""

    token: str
    finger_id: int
    t_press: float
    t_release: float
    target_world: np.ndarray
    wrist_pos_L: np.ndarray
    wrist_pos_R: np.ndarray
    rel_x: float
    rel_y: float


def _ensure_wrist_reachable(
    wrist_pos: np.ndarray,
    target_world: np.ndarray,
    skel: HandSkeleton,
    digit: int,
    wrist_euler: np.ndarray,
    max_ratio: float = 0.90,
) -> np.ndarray:
    """Shift and lower wrist_pos if needed so digit IK reaches target_world cleanly."""
    rot = _euler_xyz_to_matrix(float(wrist_euler[0]), float(wrist_euler[1]), float(wrist_euler[2]))
    rot_inv = rot.T
    mcp_offset_world = rot @ skel.mcp_offsets[digit]
    l_total = float(np.sum(skel.phalanx_lengths[digit]))

    d_local = rot_inv @ (target_world - (wrist_pos + mcp_offset_world))
    dist = float(np.linalg.norm(d_local))
    max_abduct = 0.75 if digit == 0 else 0.38
    raw_yaw = float(np.arctan2(-d_local[0], max(d_local[1], 1e-5)))
    yaw_err = abs(raw_yaw - float(skel.base_splay[digit]))
    min_fwd = 0.015

    if dist <= max_ratio * l_total and yaw_err <= 0.85 * max_abduct and d_local[1] >= min_fwd:
        return wrist_pos

    # Clamp yaw toward natural splay so IK abduction limit is never hit
    clamped_yaw = float(
        np.clip(
            raw_yaw,
            float(skel.base_splay[digit]) - 0.80 * max_abduct,
            float(skel.base_splay[digit]) + 0.80 * max_abduct,
        )
    )
    r_dir_xy = np.array([-np.sin(clamped_yaw), np.cos(clamped_yaw)], dtype=np.float64)
    r_curr = max(float(d_local[0] * r_dir_xy[0] + d_local[1] * r_dir_xy[1]), min_fwd)
    z_curr = float(d_local[2])

    target_dist = min(float(np.hypot(r_curr, z_curr)), max_ratio * 0.96 * l_total)
    min_dist = 0.42 * l_total
    target_dist = max(target_dist, min_dist)

    # Preserve elevation ratio when reachable; otherwise lower wrist toward desk
    scale = target_dist / max(float(np.hypot(r_curr, z_curr)), 1e-6)
    r_des = max(r_curr * scale, min_fwd)
    z_des_sq = max(target_dist * target_dist - r_des * r_des, 0.0)
    z_des_mag = float(np.sqrt(z_des_sq))
    z_des = z_curr * scale
    if abs(z_des) > z_des_mag:
        z_des = float(np.sign(z_des if z_des != 0.0 else -1.0) * z_des_mag)

    d_desired = np.array([r_des * r_dir_xy[0], r_des * r_dir_xy[1], z_des], dtype=np.float64)
    adjusted = target_world - mcp_offset_world - (rot @ d_desired)
    adjusted[2] = max(float(adjusted[2]), 0.025)
    return adjusted


def plan_keystrokes(
    persona: TypingPersona,
    keyboard: VirtualKeyboard,
    text: str,
    rng: np.random.Generator,
    fps: int = 60,
    *,
    edits: dict[int, dict[str, int]] | None = None,
    original: list[PlannedKeystroke] | None = None,
) -> list[PlannedKeystroke]:
    """Plan finger assignments, wrist translations, timings, and typos for target text."""
    if edits and original is None:
        # Replay the unedited schedule to keep event identities and unrelated fingers stable.
        import copy

        original = plan_keystrokes(persona, keyboard, text, copy.deepcopy(rng), fps)
        if any(i < 0 or i >= len(original) for i in edits):
            raise ValueError("Unknown event index")
    intended_tokens = [char_to_token(ch) for ch in text]

    # Inject occasional typos followed by immediate Backspace correction
    emitted_tokens: list[str] = []
    for tok in intended_tokens:
        if tok not in ("space", "backspace") and float(rng.random()) < persona.typo_prob:
            wrong = neighboring_keys(tok, rng)
            if wrong != tok:
                emitted_tokens.append(wrong)
                emitted_tokens.append("backspace")
        emitted_tokens.append(tok)

    active_ids = [i for i, flag in enumerate(persona.active_fingers) if flag]
    if not active_ids:
        raise ValueError("TypingPersona must have at least one active finger")

    skel_L = HandSkeleton(hand_id=0, palm_width=persona.palm_width)
    skel_R = HandSkeleton(hand_id=1, palm_width=persona.palm_width)
    tip_offsets_L = skel_L.resting_tip_offsets(BASE_EULER_L, curl=0.35)
    tip_offsets_R = skel_R.resting_tip_offsets(BASE_EULER_R, curl=0.35)

    # Scale resting wrist height from palm anatomy so fingertips hover near persona.hover_height
    rest_wrist_z_L = -float(np.mean(tip_offsets_L[:, 2])) + persona.hover_height
    rest_wrist_z_R = -float(np.mean(tip_offsets_R[:, 2])) + persona.hover_height

    # Resting fingertip XY offsets relative to each wrist in world space
    finger_rel_wrist = np.zeros((10, 2), dtype=np.float64)
    for f in range(10):
        hand, digit = finger_to_hand_digit(f)
        offsets = tip_offsets_L if hand == 0 else tip_offsets_R
        finger_rel_wrist[f] = offsets[digit, :2]

    # Initialize wrists in world coordinates at t=0
    wrist_L = keyboard.canonical_to_world(_CANONICAL_WRIST_L, t=0.0)
    wrist_L[2] = rest_wrist_z_L
    wrist_R = keyboard.canonical_to_world(_CANONICAL_WRIST_R, t=0.0)
    wrist_R[2] = rest_wrist_z_R

    mu_iki = 60.0 / (5.0 * persona.wpm)
    min_step = 2.0 / fps
    t_curr = 0.25  # initial lead-in hover time (15 frames at 60 FPS)
    prev_finger: int | None = None
    prev_release = 0.0
    last_release_by_finger: dict[int, float] = {}

    planned: list[PlannedKeystroke] = []

    for idx, tok in enumerate(emitted_tokens):
        # Timing
        if idx > 0:
            # Log-normal IKI with mean mu_iki
            sigma = persona.iki_sigma
            mu_ln = float(np.log(mu_iki) - 0.5 * sigma * sigma)
            iki = float(np.clip(rng.lognormal(mean=mu_ln, sigma=sigma), 0.065, 0.85))
            t_press = t_curr + iki
        else:
            t_press = t_curr

        hold = float(rng.uniform(0.055, 0.115))
        hold = max(hold, 2.0 / fps)

        # Biomechanical cost-minimizing finger selection
        best_finger = active_ids[0]
        best_cost = float("inf")

        for f in () if persona.style_bucket == "10-finger" else active_ids:
            hand = 0 if f <= 4 else 1
            cur_wrist = wrist_L if hand == 0 else wrist_R
            rest_world_xy = cur_wrist[:2] + finger_rel_wrist[f]
            rest_canon_xy = keyboard.world_to_canonical(rest_world_xy, t=t_press)
            key_world = keyboard.key_world_pos(
                tok, t=t_press, finger_x_hint=float(rest_canon_xy[0])
            )
            reach_dist = float(np.linalg.norm(key_world[:2] - rest_world_xy))

            # Wrist travel penalty beyond comfortable 3.5 cm finger reach
            wrist_travel = max(0.0, reach_dist - 0.035)
            cost = reach_dist + 1.4 * wrist_travel + float(_FINGER_BASE_COST[f])

            # Cross-midline penalty
            key_canon = keyboard.world_to_canonical(key_world[:2], t=t_press)
            if (hand == 0 and key_canon[0] > 0.5 * KEY_PITCH) or (
                hand == 1 and key_canon[0] < -0.5 * KEY_PITCH
            ):
                cost += 0.035

            # Thumb specialization
            if tok == "space":
                if f in (4, 5):
                    cost -= 0.045
            elif f in (4, 5) and len(active_ids) > 2:
                cost += 0.055

            # Dynamic substitution / repetition penalty
            if prev_finger is not None and f == prev_finger and len(active_ids) > 1:
                cost += 0.018

            # Stable home-key preference even when a wrist moved on the previous stroke.
            home = _FINGER_HOME_CANONICAL[f]
            cost += 0.85 * float(np.linalg.norm(home - key_canon[:2]))
            if cost < best_cost:
                best_cost = cost
                best_finger = f

        if persona.style_bucket == "10-finger":
            if tok == "space":
                best_finger = min(
                    (4, 5),
                    key=lambda f: abs(finger_rel_wrist[f, 0] + (wrist_L if f == 4 else wrist_R)[0]),
                )
            else:
                best_finger = TOUCH_FINGER[tok]

        if original is not None:
            edit = edits.get(idx, {})
            best_finger = edit.get("finger_id", original[idx].finger_id)
            if best_finger not in active_ids:
                raise ValueError(f"Event {idx}: inactive finger {best_finger}, choose {active_ids}")

        # Independent of overrides. Only compress nearby strokes, not slow typing pauses.
        overlap_draw = rng.random()
        if idx and best_finger != prev_finger and overlap_draw < persona.rollover_ratio:
            earliest = max(t_curr + min_step, prev_release - persona.rollover_ratio * hold)
            t_press = max(earliest, t_press - min(0.035, 0.25 * (t_press - t_curr)))

        # Ensure a finger always releases its previous key before pressing the next key
        if best_finger in last_release_by_finger:
            min_same_finger_gap = max(2.0 / fps, 0.035)
            t_press = max(t_press, last_release_by_finger[best_finger] + min_same_finger_gap)

        if original is not None:
            # The constraints use zero-based Core frames, not Blender's 1-based cursor.
            base = original[idx]
            fp = edit.get("frame_press", round(base.t_press * fps))
            first = max(
                0,
                round(t_curr * fps) + 1 if idx else 0,
                round(last_release_by_finger.get(best_finger, -1) * fps) + 2,
            )
            if fp < first:
                raise ValueError(f"Event {idx}: first feasible Blender frame is {first + 1}")
            t_press = fp / fps if "frame_press" in edit else base.t_press
            hold = base.t_release - base.t_press
        t_release = t_press + hold

        # Target world position with realistic landing jitter
        hand, digit = finger_to_hand_digit(best_finger)
        cur_wrist = wrist_L if hand == 0 else wrist_R
        rest_world_xy = cur_wrist[:2] + finger_rel_wrist[best_finger]
        rest_canon_xy = keyboard.world_to_canonical(rest_world_xy, t=t_press)
        key_world = keyboard.key_world_pos(tok, t=t_press, finger_x_hint=float(rest_canon_xy[0]))
        jitter = rng.normal(0.0, persona.tap_jitter_std, size=2)
        tap_world = np.array(
            [key_world[0] + jitter[0], key_world[1] + jitter[1], 0.0], dtype=np.float64
        )

        # Update wrist position for the active hand to comfortably reach tap_world
        desired_wrist_xy = tap_world[:2] - finger_rel_wrist[best_finger]
        # Partial wrist follow (75% toward ideal, 25% finger extension), then guarantee reachability
        if hand == 0:
            wrist_L = np.array(
                [
                    0.25 * wrist_L[0] + 0.75 * desired_wrist_xy[0],
                    0.25 * wrist_L[1] + 0.75 * desired_wrist_xy[1],
                    rest_wrist_z_L,
                ],
                dtype=np.float64,
            )
            wrist_L = _ensure_wrist_reachable(
                wrist_L, tap_world, skel_L, digit, BASE_EULER_L, max_ratio=0.90
            )
        else:
            wrist_R = np.array(
                [
                    0.25 * wrist_R[0] + 0.75 * desired_wrist_xy[0],
                    0.25 * wrist_R[1] + 0.75 * desired_wrist_xy[1],
                    rest_wrist_z_R,
                ],
                dtype=np.float64,
            )
            wrist_R = _ensure_wrist_reachable(
                wrist_R, tap_world, skel_R, digit, BASE_EULER_R, max_ratio=0.90
            )

        # Protect the active target. The resting hand yields when a reach crosses
        # the midpoint, particularly when only two fingers are used. Both wrists
        # share the same interpolation weights, preserving this lower bound.
        gap = persona.palm_width
        if hand == 0:
            wrist_R[0] = max(wrist_R[0], wrist_L[0] + gap)
        else:
            wrist_L[0] = min(wrist_L[0], wrist_R[0] - gap)
        rel_x, rel_y = keyboard.world_to_rel(tap_world[:2], t=t_press)
        planned.append(
            PlannedKeystroke(
                token=tok,
                finger_id=best_finger,
                t_press=t_press,
                t_release=t_release,
                target_world=tap_world,
                wrist_pos_L=wrist_L.copy(),
                wrist_pos_R=wrist_R.copy(),
                rel_x=rel_x,
                rel_y=rel_y,
            )
        )

        t_curr = t_press
        prev_finger = best_finger
        prev_release = t_release
        last_release_by_finger[best_finger] = t_release

    return planned
