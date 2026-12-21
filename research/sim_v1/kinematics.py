"""Continuous 60 FPS minimum-jerk kinematic trajectory generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.sim_v1.hand_model import HandSkeleton
from research.sim_v1.persona import PlannedKeystroke, TypingPersona, finger_to_hand_digit


def minimum_jerk(tau: float) -> float:
    """Minimum-jerk scalar blending curve on [0, 1] with zero endpoint vel/acc."""
    t = float(np.clip(tau, 0.0, 1.0))
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t))


@dataclass(frozen=True)
class KeyEventRecord:
    """Frame-aligned keystroke event."""

    frame_press: int
    frame_release: int
    token: str
    finger_id: int
    rel_x: float
    rel_y: float


def _interpolate_wrist(
    t: float,
    times: np.ndarray,
    positions: np.ndarray,
) -> np.ndarray:
    """Smooth minimum-jerk interpolation of wrist position across keystroke times."""
    if t <= times[0]:
        return positions[0].copy()
    if t >= times[-1]:
        return positions[-1].copy()
    idx = int(np.searchsorted(times, t, side="right")) - 1
    t0 = float(times[idx])
    t1 = float(times[idx + 1])
    if t1 <= t0 + 1e-9:
        return positions[idx + 1].copy()
    s = minimum_jerk((t - t0) / (t1 - t0))
    return (1.0 - s) * positions[idx] + s * positions[idx + 1]


def simulate_trajectory(
    persona: TypingPersona,
    planned: list[PlannedKeystroke],
    fps: int = 60,
) -> tuple[np.ndarray, np.ndarray, list[KeyEventRecord]]:
    """Generate clean 60 FPS world-space hand landmarks (T, 2, 21, 3) and key events."""
    if not planned:
        raise ValueError("planned keystrokes must not be empty")

    t_end = planned[-1].t_release + 0.25
    num_frames = int(np.ceil(t_end * fps)) + 1
    times = np.arange(num_frames, dtype=np.float64) / float(fps)

    # Precompute keystroke event frames (strictly frame_press < frame_release)
    events: list[KeyEventRecord] = []
    for k in planned:
        fp = int(round(k.t_press * fps))
        fr = int(round(k.t_release * fps))
        if fr <= fp:
            fr = fp + 1
        fp = min(fp, num_frames - 2)
        fr = min(max(fr, fp + 1), num_frames - 1)
        events.append(
            KeyEventRecord(
                frame_press=fp,
                frame_release=fr,
                token=k.token,
                finger_id=k.finger_id,
                rel_x=k.rel_x,
                rel_y=k.rel_y,
            )
        )

    # Group planned keystrokes by finger_id for co-articulated approach/retract scheduling
    per_finger: dict[int, list[PlannedKeystroke]] = {f: [] for f in range(10)}
    for k in planned:
        per_finger[k.finger_id].append(k)

    ks_times = np.array([k.t_press for k in planned], dtype=np.float64)
    wrist_L_pts = np.array([k.wrist_pos_L for k in planned], dtype=np.float64)
    wrist_R_pts = np.array([k.wrist_pos_R for k in planned], dtype=np.float64)

    skel_L = HandSkeleton(hand_id=0, palm_width=persona.palm_width)
    skel_R = HandSkeleton(hand_id=1, palm_width=persona.palm_width)

    landmarks = np.zeros((num_frames, 2, 21, 3), dtype=np.float64)
    hand_present = np.ones((num_frames, 2), dtype=bool)

    # Slight downward palm tilt toward keyboard
    base_euler_L = np.array([-0.08, 0.04, -0.05], dtype=np.float64)
    base_euler_R = np.array([-0.08, -0.04, 0.05], dtype=np.float64)

    # Precompute hover offset per (hand, digit) from resting curl pose
    hover_local_L = skel_L.solve_pose(np.zeros(3), base_euler_L)
    hover_local_R = skel_R.solve_pose(np.zeros(3), base_euler_R)

    for t_idx, t in enumerate(times):
        wL = _interpolate_wrist(float(t), ks_times, wrist_L_pts)
        wR = _interpolate_wrist(float(t), ks_times, wrist_R_pts)

        # Subtle natural breathing/typing micro-motion on wrist z
        wL[2] += 0.0015 * np.sin(2.0 * np.pi * 1.1 * t)
        wR[2] += 0.0015 * np.cos(2.0 * np.pi * 1.1 * t)

        targets_L = np.full((5, 3), np.nan, dtype=np.float64)
        targets_R = np.full((5, 3), np.nan, dtype=np.float64)
        curls_L = np.full(5, 0.35, dtype=np.float64)
        curls_R = np.full(5, 0.35, dtype=np.float64)

        for f_id, f_events in per_finger.items():
            if not f_events:
                continue
            hand, digit = finger_to_hand_digit(f_id)
            wrist_cur = wL if hand == 0 else wR
            hover_tip_offset = (
                hover_local_L[4 * digit + 4] if hand == 0 else hover_local_R[4 * digit + 4]
            )
            hover_pos = wrist_cur + hover_tip_offset

            # Find active or upcoming/just-released event for this finger
            chosen_target: np.ndarray | None = None
            for ev in f_events:
                approach_start = ev.t_press - persona.anticipation_sec
                retract_end = ev.t_release + persona.anticipation_sec

                if approach_start <= t < ev.t_press:
                    # Co-articulated approach from hover to key surface
                    s = minimum_jerk((t - approach_start) / max(persona.anticipation_sec, 1e-4))
                    arc_z = 0.008 * np.sin(np.pi * s)
                    pos = (1.0 - s) * hover_pos + s * ev.target_world
                    pos[2] += arc_z
                    chosen_target = pos
                    break
                if ev.t_press <= t <= ev.t_release:
                    # Key press contact with slight key travel dip (-2.5 mm)
                    mid = 0.5 * (ev.t_press + ev.t_release)
                    half = max(0.5 * (ev.t_release - ev.t_press), 1e-4)
                    dip = -0.0025 * (1.0 - ((t - mid) / half) ** 2)
                    pos = ev.target_world.copy()
                    pos[2] += dip
                    chosen_target = pos
                    break
                if ev.t_release < t <= retract_end:
                    # Smooth retraction back to hover
                    s = minimum_jerk((t - ev.t_release) / max(persona.anticipation_sec, 1e-4))
                    chosen_target = (1.0 - s) * ev.target_world + s * hover_pos
                    break

            if chosen_target is not None:
                if hand == 0:
                    targets_L[digit] = chosen_target
                else:
                    targets_R[digit] = chosen_target

        landmarks[t_idx, 0] = skel_L.solve_pose(wL, base_euler_L, targets_L, curls_L)
        landmarks[t_idx, 1] = skel_R.solve_pose(wR, base_euler_R, targets_R, curls_R)

    return landmarks, hand_present, events
