"""Continuous 60 FPS minimum-jerk kinematic trajectory generator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from research.sim_v1.hand_model import BASE_EULER_L, BASE_EULER_R, HandSkeleton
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
    *,
    blend: float = 0.0,
    shift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[KeyEventRecord]]:
    """Generate clean 60 FPS world-space hand landmarks (T, 2, 21, 3) and key events."""
    if not 0 <= blend <= 1 or not np.isfinite(shift):
        raise ValueError("Expected flexion in [0, 1] and finite displacement")

    t_end = max((k.t_release for k in planned), default=1.75) + 0.25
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

    if not planned:
        ks_times = np.array([0.0])
        wrist_L_pts = np.array([[-0.065, -0.135, 0.085]])
        wrist_R_pts = np.array([[0.065, -0.135, 0.085]])

    skel_L = HandSkeleton(hand_id=0, palm_width=persona.palm_width)
    skel_R = HandSkeleton(hand_id=1, palm_width=persona.palm_width)

    landmarks = np.zeros((num_frames, 2, 21, 3), dtype=np.float64)
    hand_present = np.ones((num_frames, 2), dtype=bool)

    # Precompute resting tip offsets per (hand, digit) from resting curl pose
    hover_offsets_L = skel_L.resting_tip_offsets(BASE_EULER_L, curl=0.35)
    hover_offsets_R = skel_R.resting_tip_offsets(BASE_EULER_R, curl=0.35)
    antic = max(persona.anticipation_sec, 1e-4)

    # Each planned tap has one phase, regardless of how much motion comes from flexion.
    effort = np.zeros((num_frames, 2, 5))
    for ev in planned:
        h, d = finger_to_hand_digit(ev.finger_id)
        peak = (ev.t_press + ev.t_release) / 2
        phase = np.clip(1 - abs(times - peak) / (peak - ev.t_press + antic * 0.7), 0, 1)
        pulse = phase**3 * (10 - 15 * phase + 6 * phase**2)
        effort[:, h, d] = np.maximum(effort[:, h, d], pulse)
        for neighbor in (d - 1, d + 1):
            if 0 < neighbor < 5:
                effort[:, h, neighbor] = np.maximum(effort[:, h, neighbor], 0.14 * pulse)

    for t_idx, t in enumerate(times):
        wL = _interpolate_wrist(float(t), ks_times, wrist_L_pts)
        wR = _interpolate_wrist(float(t), ks_times, wrist_R_pts)

        # Subtle natural breathing/typing micro-motion on wrist z
        wL[2] += 0.0015 * np.sin(2.0 * np.pi * 1.1 * t)
        wR[2] += 0.0015 * np.cos(2.0 * np.pi * 1.1 * t)

        targets_L = np.full((5, 3), np.nan, dtype=np.float64)
        targets_R = np.full((5, 3), np.nan, dtype=np.float64)
        curls_L, curls_R = 0.35 + 0.59 * effort[t_idx]

        for f_id, f_events in per_finger.items():
            if not f_events:
                continue
            hand, digit = finger_to_hand_digit(f_id)
            wrist_cur = wL if hand == 0 else wR
            hover_tip_offset = hover_offsets_L[digit] if hand == 0 else hover_offsets_R[digit]
            hover_pos = wrist_cur + hover_tip_offset
            hover_pos[2] = max(float(hover_pos[2]), persona.hover_height)

            chosen_target: np.ndarray | None = None
            t_f = float(t)

            if t_f < f_events[0].t_press:
                # Before first keystroke: approach from hover height
                ev0 = f_events[0]
                approach_start = ev0.t_press - antic
                if t_f >= approach_start:
                    s = minimum_jerk((t_f - approach_start) / antic)
                    arc_z = 0.25 * persona.hover_height * np.sin(np.pi * s)
                    pos = (1.0 - s) * hover_pos + s * ev0.target_world
                    pos[2] += arc_z
                    chosen_target = pos
            elif t_f > f_events[-1].t_release:
                # After last keystroke: retract smoothly back to hover height
                ev_last = f_events[-1]
                retract_end = ev_last.t_release + antic
                if t_f <= retract_end:
                    s = minimum_jerk((t_f - ev_last.t_release) / antic)
                    chosen_target = (1.0 - s) * ev_last.target_world + s * hover_pos
            else:
                for i, ev in enumerate(f_events):
                    if ev.t_press <= t_f <= ev.t_release:
                        # Key press contact with slight key travel dip (-2.5 mm)
                        mid = 0.5 * (ev.t_press + ev.t_release)
                        half = max(0.5 * (ev.t_release - ev.t_press), 1e-4)
                        dip = -0.0025 * (1.0 - ((t_f - mid) / half) ** 2)
                        pos = ev.target_world.copy()
                        pos[2] += dip
                        chosen_target = pos
                        break

                    if i + 1 < len(f_events):
                        ev_next = f_events[i + 1]
                        if ev.t_release < t_f < ev_next.t_press:
                            gap = ev_next.t_press - ev.t_release
                            if gap < 2.0 * antic:
                                # Direct minimum-jerk lift arc between consecutive same-finger taps
                                s = minimum_jerk((t_f - ev.t_release) / max(gap, 1e-4))
                                pos = (1.0 - s) * ev.target_world + s * ev_next.target_world
                                lift = max(
                                    0.006,
                                    persona.hover_height * min(1.0, gap / (2.0 * antic)),
                                )
                                pos[2] += lift * np.sin(np.pi * s)
                                chosen_target = pos
                            elif t_f <= ev.t_release + antic:
                                # Retract back to hover
                                s = minimum_jerk((t_f - ev.t_release) / antic)
                                chosen_target = (1.0 - s) * ev.target_world + s * hover_pos
                            elif t_f >= ev_next.t_press - antic:
                                # Approach next key from hover
                                s = minimum_jerk((t_f - (ev_next.t_press - antic)) / antic)
                                arc_z = 0.25 * persona.hover_height * np.sin(np.pi * s)
                                pos = (1.0 - s) * hover_pos + s * ev_next.target_world
                                pos[2] += arc_z
                                chosen_target = pos
                            break

            if chosen_target is not None:
                if hand == 0:
                    targets_L[digit] = chosen_target
                else:
                    targets_R[digit] = chosen_target

        # Keep directional wrist travel, but allow the fingers to curl in mid-air.
        landmarks[t_idx, 0] = skel_L.solve_pose(wL, BASE_EULER_L, targets_L, curls_L, blend)
        landmarks[t_idx, 1] = skel_R.solve_pose(wR, BASE_EULER_R, targets_R, curls_R, blend)
        # With no physical key bed, let the hands rest farther apart.
        landmarks[t_idx, 0, :, 0] -= blend * 0.024
        landmarks[t_idx, 1, :, 0] += blend * 0.024
        travel = minimum_jerk((t / t_end - 0.28) / 0.44)
        landmarks[t_idx, :, :, 0] += shift * travel
        landmarks[t_idx, :, :, 2] += blend * (0.044 + 0.006 * np.sin(t * 2.5))

    return landmarks, hand_present, events
