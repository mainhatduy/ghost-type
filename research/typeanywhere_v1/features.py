"""Causal palm-invariant 495-dim unit-scaled motion feature extractor (no keyboard coords)."""

from __future__ import annotations

import numpy as np

# MediaPipe 21-landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# 15 joint triples (a, b, c) for cosine bend angle at vertex b
DIGIT_BEND_TRIPLES: tuple[tuple[int, int, int], ...] = (
    # Thumb
    (WRIST, THUMB_CMC, THUMB_MCP),
    (THUMB_CMC, THUMB_MCP, THUMB_IP),
    (THUMB_MCP, THUMB_IP, THUMB_TIP),
    # Index
    (WRIST, INDEX_MCP, INDEX_PIP),
    (INDEX_MCP, INDEX_PIP, INDEX_DIP),
    (INDEX_PIP, INDEX_DIP, INDEX_TIP),
    # Middle
    (WRIST, MIDDLE_MCP, MIDDLE_PIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    # Ring
    (WRIST, RING_MCP, RING_PIP),
    (RING_MCP, RING_PIP, RING_DIP),
    (RING_PIP, RING_DIP, RING_TIP),
    # Pinky
    (WRIST, PINKY_MCP, PINKY_PIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP),
    (PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

# Per-hand feature layout (309 floats):
#   pts_local / 1.8:            21 * 3 = 63  (offset   0.. 63)
#   vel_1step / (dt * 8.0):     21 * 3 = 63  (offset  63..126)
#   vel_2step / (2 * dt * 8.0): 21 * 3 = 63  (offset 126..189)
#   wrist_vel / 4.0:                     3   (offset 189..192)
#   wrist_disp / 1.5:                    3   (offset 192..195)
#   bends:                              15   (offset 195..210)
#   bend_vel / (dt * 8.0):              15   (offset 210..225)
#   jvalid:                             21   (offset 225..246)
#   pts_dev / 0.6:              21 * 3 = 63  (offset 246..309)
# Two hands (2 * 309 = 618) + inter-hand wrist vector (3) = 621 (v2.2 base)
# v2.3 desk-axis V-splay alignment features (per hand, 22 floats):
#   [cos(theta_h), sin(theta_h)]:            2
#   desk-aligned 2D fingertip reach dev:    10  (5 tips * 2)
#   desk-aligned 2D fingertip vel:          10  (5 tips * 2)
# Total v2.3 FEATURE_DIM = 621 + 2 * 22 = 665
PER_HAND_DIM = 309
PTS_DEV_OFFSET = 246
WRIST_DISP_OFFSET = 192
INTER_HAND_DIM = 3
BASE_FEATURE_DIM = 2 * PER_HAND_DIM + INTER_HAND_DIM  # 621 (v2.2 compat)
FINGERTIP_INDICES: tuple[int, ...] = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
DESK_SPLAY_PER_HAND_DIM = 22  # 2 angle + 10 reach dev + 10 vel
DESK_SPLAY_DIM = 2 * DESK_SPLAY_PER_HAND_DIM  # 44
FEATURE_DIM = BASE_FEATURE_DIM + DESK_SPLAY_DIM  # 665 (v2.3)
_MAX_SPLAY_RAD = float(np.deg2rad(50.0))

_EPS = 1e-6
_FEAT_CLAMP = 4.0


def to_isotropic(landmarks: np.ndarray, aspect_ratio: float = 16.0 / 9.0) -> np.ndarray:
    """Convert normalized `(..., 3)` image coords `(x, y, z)` to isotropic `(x, y / AR, z)`."""
    out = np.asarray(landmarks, dtype=np.float32).copy()
    out[..., 1] = out[..., 1] / float(aspect_ratio)
    return out


def dorsal_palm_chirality(hand_iso: np.ndarray, *, mirrored: bool = False) -> float:
    """Compute 2D dorsal palm chirality (invariant to 180-degree in-plane rotation).

    `cross_2d = (INDEX_MCP - PINKY_MCP)_x * (MIDDLE_MCP - WRIST)_y
              - (INDEX_MCP - PINKY_MCP)_y * (MIDDLE_MCP - WRIST)_x`
    For unmirrored palm-down views: `< 0` -> Left (`slot 0`), `> 0` -> Right (`slot 1`).
    """
    v_x = hand_iso[INDEX_MCP, :2] - hand_iso[PINKY_MCP, :2]
    v_y = hand_iso[MIDDLE_MCP, :2] - hand_iso[WRIST, :2]
    cross = float(v_x[0] * v_y[1] - v_x[1] * v_y[0])
    return -cross if mirrored else cross


def _palm_basis_from_hand(hand_iso: np.ndarray, hand_slot: int) -> tuple[np.ndarray, float]:
    """Compute orthonormal palm basis `(3, 3)` rows `(e_x, e_y, e_z)` and palm width.

    - `e_x`: medial (PINKY_MCP -> INDEX_MCP) on both hands.
    - `e_y`: distal (WRIST -> MIDDLE_MCP projected orthogonal to `e_x`), so
      `dot(e_y, MIDDLE_MCP - WRIST) > 0` on **both** Left (`slot 0`) and Right (`slot 1`).
    - `e_z`: palmar normal (into the typing surface) on both hands.
    """
    vec_x = hand_iso[INDEX_MCP] - hand_iso[PINKY_MCP]
    scale = float(np.linalg.norm(vec_x))
    if scale < _EPS:
        return np.eye(3, dtype=np.float32), 1e-3

    e_x = vec_x / scale
    vec_y = hand_iso[MIDDLE_MCP] - hand_iso[WRIST]
    y_orth = vec_y - float(np.dot(vec_y, e_x)) * e_x
    norm_y = float(np.linalg.norm(y_orth))
    if norm_y < _EPS:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fallback, e_x))) > 0.9:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        y_orth = fallback - float(np.dot(fallback, e_x)) * e_x
        norm_y = float(np.linalg.norm(y_orth))
    e_y = y_orth / max(norm_y, _EPS)

    raw_z = np.cross(e_x, e_y)
    if hand_slot == 0:
        raw_z = -raw_z
    norm_z = float(np.linalg.norm(raw_z))
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float32) if norm_z < _EPS else raw_z / norm_z

    basis = np.stack([e_x, e_y, e_z], axis=0).astype(np.float32)
    return basis, scale


def _orthonormalize_basis(basis: np.ndarray) -> np.ndarray:
    """Re-orthonormalize an EMA-smoothed `(3, 3)` row basis preserving axis directions."""
    e_x = basis[0].astype(np.float32)
    nx = float(np.linalg.norm(e_x))
    if nx < _EPS:
        return np.eye(3, dtype=np.float32)
    e_x = e_x / nx

    y_ref = basis[1].astype(np.float32)
    y_orth = y_ref - float(np.dot(y_ref, e_x)) * e_x
    ny = float(np.linalg.norm(y_orth))
    if ny < _EPS:
        fallback = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(fallback, e_x))) > 0.9:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        y_orth = fallback - float(np.dot(fallback, e_x)) * e_x
        ny = float(np.linalg.norm(y_orth))
    e_y = y_orth / max(ny, _EPS)
    if float(np.dot(e_y, y_ref)) < 0.0:
        e_y = -e_y

    e_z = np.cross(e_x, e_y).astype(np.float32)
    nz = float(np.linalg.norm(e_z))
    e_z = np.array([0.0, 0.0, 1.0], dtype=np.float32) if nz < _EPS else e_z / nz
    if float(np.dot(e_z, basis[2])) < 0.0:
        e_z = -e_z

    return np.stack([e_x, e_y, e_z], axis=0).astype(np.float32)


def _digit_bend_cosines(pts_local: np.ndarray) -> np.ndarray:
    """Compute cosine of 15 digit joint bend angles from `(21, 3)` joint positions."""
    out = np.zeros(len(DIGIT_BEND_TRIPLES), dtype=np.float32)
    for i, (a, b, c) in enumerate(DIGIT_BEND_TRIPLES):
        u = pts_local[a] - pts_local[b]
        v = pts_local[c] - pts_local[b]
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu > _EPS and nv > _EPS:
            out[i] = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return out


class PalmInvariantMotionFeatures:
    """Strictly causal streaming extractor producing unit-scaled 495-dim features per frame.

    `step(landmarks_frame, present_frame)` and `extract(landmarks, present)` produce
    identical float32 outputs.
    """

    def __init__(
        self,
        *,
        aspect_ratio: float = 16.0 / 9.0,
        fps: float = 60.0,
        ema_alpha: float = 0.35,
        z_ema_alpha: float = 0.45,
        home_alpha: float = 0.012,
        rest_alpha: float = 0.015,
        mirrored: bool = False,
        include_desk_splay: bool = True,
    ) -> None:
        self.aspect_ratio = float(aspect_ratio)
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.ema_alpha = float(ema_alpha)
        self.z_ema_alpha = float(z_ema_alpha)
        self.home_alpha = float(home_alpha)
        self.rest_alpha = float(rest_alpha)
        self.mirrored = bool(mirrored)
        self.include_desk_splay = bool(include_desk_splay)
        self.feature_dim = FEATURE_DIM if self.include_desk_splay else BASE_FEATURE_DIM
        self.reset()

    def reset(self) -> None:
        """Clear all causal streaming state."""
        self._ema_basis: list[np.ndarray | None] = [None, None]
        self._ema_scale: list[float | None] = [None, None]
        self._ema_local_z: list[np.ndarray | None] = [None, None]
        self._ema_wrist_home: list[np.ndarray | None] = [None, None]
        self._ema_local_rest: list[np.ndarray | None] = [None, None]
        self._prev_wrist: list[np.ndarray | None] = [None, None]
        self._prev_local_pos: list[np.ndarray | None] = [None, None]
        self._prev2_local_pos: list[np.ndarray | None] = [None, None]
        self._prev_bends: list[np.ndarray | None] = [None, None]
        self._ema_desk_tip_rest: list[np.ndarray | None] = [None, None]
        self._prev_desk_tip: list[np.ndarray | None] = [None, None]

    def _assign_slots(
        self,
        hands_iso: np.ndarray,
        present: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Map detected hands into anatomical slots `[Left=0, Right=1]` via dorsal chirality."""
        assigned_iso = np.zeros((2, 21, 3), dtype=np.float32)
        assigned_valid = np.zeros(2, dtype=bool)

        valid_idxs = [i for i in range(min(2, hands_iso.shape[0])) if bool(present[i])]
        if not valid_idxs:
            return assigned_iso, assigned_valid

        if len(valid_idxs) == 1:
            idx = valid_idxs[0]
            h = hands_iso[idx]
            if not np.all(np.isfinite(h)):
                return assigned_iso, assigned_valid
            c = dorsal_palm_chirality(h, mirrored=self.mirrored)
            if abs(c) > 1e-6:
                slot = 0 if c < 0.0 else 1
            elif self._prev_wrist[0] is not None and self._prev_wrist[1] is None:
                slot = 0
            elif self._prev_wrist[1] is not None and self._prev_wrist[0] is None:
                slot = 1
            elif self._prev_wrist[0] is not None and self._prev_wrist[1] is not None:
                d0 = float(np.linalg.norm(h[WRIST, :2] - self._prev_wrist[0][:2]))
                d1 = float(np.linalg.norm(h[WRIST, :2] - self._prev_wrist[1][:2]))
                slot = 0 if d0 <= d1 else 1
            else:
                slot = 0 if h[WRIST, 0] < 0.5 else 1
            assigned_iso[slot] = h
            assigned_valid[slot] = True
            return assigned_iso, assigned_valid

        # Two hands present: prefer opposite chirality, else continuity / x-order tie-break
        h0, h1 = hands_iso[valid_idxs[0]], hands_iso[valid_idxs[1]]
        f0, f1 = bool(np.all(np.isfinite(h0))), bool(np.all(np.isfinite(h1)))
        if not f0 and not f1:
            return assigned_iso, assigned_valid
        if f0 and not f1:
            return self._assign_slots(h0[None, ...], np.array([True]))
        if f1 and not f0:
            return self._assign_slots(h1[None, ...], np.array([True]))

        c0 = dorsal_palm_chirality(h0, mirrored=self.mirrored)
        c1 = dorsal_palm_chirality(h1, mirrored=self.mirrored)

        if c0 < 0.0 and c1 > 0.0:
            left_h, right_h = h0, h1
        elif c1 < 0.0 and c0 > 0.0:
            left_h, right_h = h1, h0
        elif self._prev_wrist[0] is not None and self._prev_wrist[1] is not None:
            # Minimize total 2D wrist displacement from previous frame
            cost_keep = float(
                np.linalg.norm(h0[WRIST, :2] - self._prev_wrist[0][:2])
                + np.linalg.norm(h1[WRIST, :2] - self._prev_wrist[1][:2])
            )
            cost_swap = float(
                np.linalg.norm(h1[WRIST, :2] - self._prev_wrist[0][:2])
                + np.linalg.norm(h0[WRIST, :2] - self._prev_wrist[1][:2])
            )
            if cost_keep <= cost_swap:
                left_h, right_h = h0, h1
            else:
                left_h, right_h = h1, h0
        elif abs(c0 - c1) > 1e-6:
            if c0 < c1:
                left_h, right_h = h0, h1
            else:
                left_h, right_h = h1, h0
        else:
            if h0[WRIST, 0] <= h1[WRIST, 0]:
                left_h, right_h = h0, h1
            else:
                left_h, right_h = h1, h0

        assigned_iso[0] = left_h
        assigned_iso[1] = right_h
        assigned_valid[0] = True
        assigned_valid[1] = True
        return assigned_iso, assigned_valid

    def step(self, landmarks_frame: np.ndarray, present_frame: np.ndarray) -> np.ndarray:
        """Extract one causal 495-dim unit-scaled feature vector from `(2, 21, 3)` and `(2,)`."""
        hands_iso = to_isotropic(landmarks_frame, self.aspect_ratio)
        present = np.asarray(present_frame, dtype=bool)
        assigned_iso, assigned_valid = self._assign_slots(hands_iso, present)

        feat = np.zeros(self.feature_dim, dtype=np.float32)
        bases: list[np.ndarray | None] = [None, None]
        scales: list[float] = [0.0, 0.0]
        wrists: list[np.ndarray | None] = [None, None]
        valid_hands: list[np.ndarray | None] = [None, None]

        dt = self.dt
        v1_scale = dt * 8.0
        v2_scale = 2.0 * dt * 8.0

        for h in range(2):
            offset = h * PER_HAND_DIM
            if not assigned_valid[h]:
                # Reset derivative & smoothing state on dropout so re-appearance has no spike
                self._ema_local_z[h] = None
                self._prev_wrist[h] = None
                self._prev_local_pos[h] = None
                self._prev2_local_pos[h] = None
                self._prev_bends[h] = None
                self._prev_desk_tip[h] = None
                continue

            hand = assigned_iso[h]
            raw_basis, raw_scale = _palm_basis_from_hand(hand, h)

            if self._ema_basis[h] is None or self._ema_scale[h] is None:
                basis = raw_basis
                scale = raw_scale
            else:
                a = self.ema_alpha
                blended = (1.0 - a) * self._ema_basis[h] + a * raw_basis
                basis = _orthonormalize_basis(blended)
                scale = float((1.0 - a) * self._ema_scale[h] + a * raw_scale)

            scale = max(scale, 1e-3)
            self._ema_basis[h] = basis
            self._ema_scale[h] = scale
            bases[h] = basis
            scales[h] = scale

            wrist = hand[WRIST]
            wrists[h] = wrist
            valid_hands[h] = hand

            # Transform joints to palm-local frame scaled by palm width
            pts_local = ((hand - wrist[None, :]) @ basis.T) / scale
            pts_local = pts_local.astype(np.float32)

            # Causal depth denoising before computing derivatives
            if self._ema_local_z[h] is None:
                z_smooth = pts_local[:, 2].copy()
            else:
                za = self.z_ema_alpha
                z_smooth = ((1.0 - za) * self._ema_local_z[h] + za * pts_local[:, 2]).astype(
                    np.float32
                )
            self._ema_local_z[h] = z_smooth
            pts_local[:, 2] = z_smooth

            # 1-step and 2-step smoothed causal velocities (unit-scaled)
            if self._prev_local_pos[h] is None:
                vel1 = np.zeros_like(pts_local)
                vel2 = np.zeros_like(pts_local)
            else:
                vel1 = (pts_local - self._prev_local_pos[h]) / v1_scale
                if self._prev2_local_pos[h] is None:
                    vel2 = vel1.copy()
                else:
                    vel2 = (pts_local - self._prev2_local_pos[h]) / v2_scale

            # Causal palm-local wrist translation velocity (palm-width / s, scaled by 4.0)
            if self._prev_wrist[h] is None:
                wrist_vel = np.zeros(3, dtype=np.float32)
            else:
                wrist_vel = (((wrist - self._prev_wrist[h]) @ basis.T) / (scale * dt)) / 4.0

            # Slow causal wrist anchor for calibration-free excursion (zero on frame 0)
            if self._ema_wrist_home[h] is None:
                self._ema_wrist_home[h] = wrist.copy()
            else:
                ha = self.home_alpha
                self._ema_wrist_home[h] = (
                    (1.0 - ha) * self._ema_wrist_home[h] + ha * wrist
                ).astype(np.float32)
            wrist_disp = (((wrist - self._ema_wrist_home[h]) @ basis.T) / scale) / 1.5

            bends = _digit_bend_cosines(pts_local)
            if self._prev_bends[h] is None:
                bend_vel = np.zeros_like(bends)
            else:
                bend_vel = (bends - self._prev_bends[h]) / v1_scale

            jvalid = np.ones(21, dtype=np.float32)

            # Update causal state
            self._prev_wrist[h] = wrist.copy()
            self._prev2_local_pos[h] = (
                self._prev_local_pos[h].copy()
                if self._prev_local_pos[h] is not None
                else pts_local.copy()
            )
            self._prev_local_pos[h] = pts_local.copy()
            self._prev_bends[h] = bends.copy()

            # Slow causal per-joint resting pose EMA for static-bias-canceled reach deviation
            if self._ema_local_rest[h] is None:
                self._ema_local_rest[h] = pts_local.copy()
            else:
                ra = self.rest_alpha
                self._ema_local_rest[h] = (
                    (1.0 - ra) * self._ema_local_rest[h] + ra * pts_local
                ).astype(np.float32)
            pts_dev = np.clip(
                (pts_local - self._ema_local_rest[h]) / 0.6,
                -_FEAT_CLAMP,
                _FEAT_CLAMP,
            ).reshape(-1)

            # Pack 309 unit-scaled O(1) features
            pos_scaled = np.clip(pts_local / 1.8, -_FEAT_CLAMP, _FEAT_CLAMP).reshape(-1)
            vel1_scaled = np.clip(vel1, -_FEAT_CLAMP, _FEAT_CLAMP).reshape(-1)
            vel2_scaled = np.clip(vel2, -_FEAT_CLAMP, _FEAT_CLAMP).reshape(-1)
            wvel_scaled = np.clip(wrist_vel, -_FEAT_CLAMP, _FEAT_CLAMP).astype(np.float32)
            wdisp_scaled = np.clip(wrist_disp, -_FEAT_CLAMP, _FEAT_CLAMP).astype(np.float32)
            bvel_scaled = np.clip(bend_vel, -_FEAT_CLAMP, _FEAT_CLAMP).astype(np.float32)

            cursor = offset
            feat[cursor : cursor + 63] = pos_scaled
            cursor += 63
            feat[cursor : cursor + 63] = vel1_scaled
            cursor += 63
            feat[cursor : cursor + 63] = vel2_scaled
            cursor += 63
            feat[cursor : cursor + 3] = wvel_scaled
            cursor += 3
            feat[cursor : cursor + 3] = wdisp_scaled
            cursor += 3
            feat[cursor : cursor + 15] = bends
            cursor += 15
            feat[cursor : cursor + 15] = bvel_scaled
            cursor += 15
            feat[cursor : cursor + 21] = jvalid
            cursor += 21
            feat[cursor : cursor + 63] = pts_dev

        # Inter-hand wrist vector in mean palm basis when both hands are valid.
        # Construct mean_basis from summed distal axes (e_y) and summed palmar normals (e_z)
        # so opposite Left/Right medial axes (e_x) never cancel to ~0.
        if (
            wrists[0] is not None
            and wrists[1] is not None
            and bases[0] is not None
            and bases[1] is not None
        ):
            y_sum = bases[0][1] + bases[1][1]
            ny = float(np.linalg.norm(y_sum))
            ey = bases[0][1].copy() if ny < _EPS else (y_sum / ny)
            z_sum = bases[0][2] + bases[1][2]
            z_orth = z_sum - float(np.dot(z_sum, ey)) * ey
            nz = float(np.linalg.norm(z_orth))
            if nz < _EPS:
                ez = np.cross(bases[0][0], ey).astype(np.float32)
                nez = float(np.linalg.norm(ez))
                ez = np.array([0.0, 0.0, 1.0], dtype=np.float32) if nez < _EPS else (ez / nez)
            else:
                ez = z_orth / nz
            ex = np.cross(ey, ez).astype(np.float32)
            nex = float(np.linalg.norm(ex))
            ex = np.array([1.0, 0.0, 0.0], dtype=np.float32) if nex < _EPS else (ex / nex)
            mean_basis = np.stack([ex, ey, ez], axis=0).astype(np.float32)
            mean_scale = max(0.5 * (scales[0] + scales[1]), 1e-3)
            inter = ((wrists[1] - wrists[0]) @ mean_basis.T) / (mean_scale * 4.0)
            feat[2 * PER_HAND_DIM : BASE_FEATURE_DIM] = np.clip(
                inter, -_FEAT_CLAMP, _FEAT_CLAMP
            ).astype(np.float32)

        # v2.3: Desk-axis V-splay de-rotation features (44 floats at offset 621..665).
        # Uses slow causal wrist anchors to align fingertip reach/velocity with user desk axes.
        if (
            self.include_desk_splay
            and self._ema_wrist_home[0] is not None
            and self._ema_wrist_home[1] is not None
        ):
            diff_xy = self._ema_wrist_home[1][:2] - self._ema_wrist_home[0][:2]
            nd = float(np.linalg.norm(diff_xy))
            if nd > 1e-4:
                u_desk_x = (diff_xy / nd).astype(np.float32)
                cand_y = np.array([-u_desk_x[1], u_desk_x[0]], dtype=np.float32)
                ref_y = np.zeros(2, dtype=np.float32)
                if bases[0] is not None:
                    ref_y += bases[0][1, :2]
                if bases[1] is not None:
                    ref_y += bases[1][1, :2]
                if float(np.dot(ref_y, cand_y)) < 0.0:
                    cand_y = -cand_y
                u_desk_y = cand_y
                desk_rot = np.stack([u_desk_x, u_desk_y], axis=0)  # (2, 2)

                tip_idx = list(FINGERTIP_INDICES)
                for h in range(2):
                    hand_h = valid_hands[h]
                    basis_h = bases[h]
                    wrist_h = wrists[h]
                    if hand_h is None or basis_h is None or wrist_h is None:
                        continue
                    f2d = basis_h[1, :2].astype(np.float32)
                    nf = float(np.linalg.norm(f2d))
                    if nf > _EPS:
                        f2d = f2d / nf
                        sin_t = float(u_desk_y[0] * f2d[1] - u_desk_y[1] * f2d[0])
                        cos_t = float(u_desk_y[0] * f2d[0] + u_desk_y[1] * f2d[1])
                        theta = float(
                            np.clip(np.arctan2(sin_t, cos_t), -_MAX_SPLAY_RAD, _MAX_SPLAY_RAD)
                        )
                    else:
                        theta = 0.0

                    sc = max(scales[h], 1e-3)
                    # Fingertip 2D coordinates relative to wrist in desk-aligned unit frame
                    tip_rel_xy = (hand_h[tip_idx, :2] - wrist_h[None, :2]) / sc  # (5, 2)
                    tip_desk = (tip_rel_xy @ desk_rot.T).astype(np.float32)  # (5, 2)

                    if self._ema_desk_tip_rest[h] is None:
                        self._ema_desk_tip_rest[h] = tip_desk.copy()
                    else:
                        ra = self.rest_alpha
                        self._ema_desk_tip_rest[h] = (
                            (1.0 - ra) * self._ema_desk_tip_rest[h] + ra * tip_desk
                        ).astype(np.float32)
                    desk_dev = np.clip(
                        (tip_desk - self._ema_desk_tip_rest[h]) / 0.6,
                        -_FEAT_CLAMP,
                        _FEAT_CLAMP,
                    ).reshape(-1)

                    if self._prev_desk_tip[h] is None:
                        desk_vel = np.zeros(10, dtype=np.float32)
                    else:
                        desk_vel = np.clip(
                            (tip_desk - self._prev_desk_tip[h]) / v1_scale,
                            -_FEAT_CLAMP,
                            _FEAT_CLAMP,
                        ).reshape(-1)
                    self._prev_desk_tip[h] = tip_desk.copy()

                    off = BASE_FEATURE_DIM + h * DESK_SPLAY_PER_HAND_DIM
                    feat[off] = float(np.cos(theta))
                    feat[off + 1] = float(np.sin(theta))
                    feat[off + 2 : off + 12] = desk_dev
                    feat[off + 12 : off + 22] = desk_vel

        return feat

    def extract(self, landmarks: np.ndarray, present: np.ndarray) -> np.ndarray:
        """Batch-extract causal features `(T, D)` from `(T, 2, 21, 3)` and `(T, 2)`."""
        self.reset()
        t_len = int(landmarks.shape[0])
        out = np.zeros((t_len, self.feature_dim), dtype=np.float32)
        for t in range(t_len):
            out[t] = self.step(landmarks[t], present[t])
        return out


def extract_motion_features(
    landmarks: np.ndarray,
    present: np.ndarray,
    *,
    aspect_ratio: float = 16.0 / 9.0,
    fps: float = 60.0,
    mirrored: bool = False,
    include_desk_splay: bool = True,
) -> np.ndarray:
    """Convenience helper to extract causal `(T, D)` features from an episode."""
    extractor = PalmInvariantMotionFeatures(
        aspect_ratio=aspect_ratio,
        fps=fps,
        mirrored=mirrored,
        include_desk_splay=include_desk_splay,
    )
    return extractor.extract(landmarks, present)
