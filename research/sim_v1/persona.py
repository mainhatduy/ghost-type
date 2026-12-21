"""Procedural TypingPersona generator and biomechanical finger-to-key planner."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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

# Canonical wrist resting positions in keyboard meters (wrist ~80 mm above desk)
_CANONICAL_WRIST_L = np.array([-2.5 * KEY_PITCH, -0.135, 0.080], dtype=np.float64)
_CANONICAL_WRIST_R = np.array([2.5 * KEY_PITCH, -0.135, 0.080], dtype=np.float64)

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


def plan_keystrokes(
    persona: TypingPersona,
    keyboard: VirtualKeyboard,
    text: str,
    rng: np.random.Generator,
    fps: int = 60,
) -> list[PlannedKeystroke]:
    """Plan finger assignments, wrist translations, timings, and typos for target text."""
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

    # Initialize wrists in world coordinates at t=0
    wrist_L = keyboard.canonical_to_world(_CANONICAL_WRIST_L[:2], t=0.0)
    wrist_L[2] = _CANONICAL_WRIST_L[2]
    wrist_R = keyboard.canonical_to_world(_CANONICAL_WRIST_R[:2], t=0.0)
    wrist_R[2] = _CANONICAL_WRIST_R[2]

    # Resting finger positions relative to their wrist in canonical space
    finger_rel_wrist = np.zeros((10, 2), dtype=np.float64)
    for f in range(10):
        base_w = _CANONICAL_WRIST_L[:2] if f <= 4 else _CANONICAL_WRIST_R[:2]
        finger_rel_wrist[f] = _FINGER_HOME_CANONICAL[f] - base_w

    mu_iki = 60.0 / (5.0 * persona.wpm)
    min_step = 2.0 / fps
    t_curr = 0.25  # initial lead-in hover time (15 frames at 60 FPS)
    prev_finger: int | None = None
    prev_release = 0.0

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

        for f in active_ids:
            hand = 0 if f <= 4 else 1
            cur_wrist = wrist_L if hand == 0 else wrist_R
            rest_world_xy = cur_wrist[:2] + finger_rel_wrist[f]
            key_world = keyboard.key_world_pos(
                tok, t=t_press, finger_x_hint=float(rest_world_xy[0])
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

            if cost < best_cost:
                best_cost = cost
                best_finger = f

        # Apply rollover overlap when consecutive keys use different fingers
        if idx > 0 and best_finger != prev_finger and persona.rollover_ratio > 0.0:
            max_overlap = persona.rollover_ratio * hold
            desired_press = max(t_curr + min_step, prev_release - max_overlap)
            if t_press > prev_release:
                # Pull t_press slightly earlier into prev_release when rollover is active
                t_press = min(t_press, desired_press) if rng.random() < 0.75 else t_press
            t_press = max(t_press, t_curr + min_step)

        t_release = t_press + hold

        # Target world position with realistic landing jitter
        hand = 0 if best_finger <= 4 else 1
        cur_wrist = wrist_L if hand == 0 else wrist_R
        rest_world_xy = cur_wrist[:2] + finger_rel_wrist[best_finger]
        key_world = keyboard.key_world_pos(tok, t=t_press, finger_x_hint=float(rest_world_xy[0]))
        jitter = rng.normal(0.0, persona.tap_jitter_std, size=2)
        tap_world = np.array(
            [key_world[0] + jitter[0], key_world[1] + jitter[1], 0.0], dtype=np.float64
        )

        # Update wrist position for the active hand to comfortably reach tap_world
        desired_wrist_xy = tap_world[:2] - finger_rel_wrist[best_finger]
        # Partial wrist follow (75% toward ideal, 25% finger extension)
        if hand == 0:
            wrist_L = np.array(
                [
                    0.25 * wrist_L[0] + 0.75 * desired_wrist_xy[0],
                    0.25 * wrist_L[1] + 0.75 * desired_wrist_xy[1],
                    _CANONICAL_WRIST_L[2],
                ],
                dtype=np.float64,
            )
        else:
            wrist_R = np.array(
                [
                    0.25 * wrist_R[0] + 0.75 * desired_wrist_xy[0],
                    0.25 * wrist_R[1] + 0.75 * desired_wrist_xy[1],
                    _CANONICAL_WRIST_R[2],
                ],
                dtype=np.float64,
            )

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

    return planned
