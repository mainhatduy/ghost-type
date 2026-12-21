"""Strictly causal palm-invariant 459-dim motion feature extractor.

No virtual keyboard coordinates or table origin are used anywhere.
Coordinate convention:
  - Input normalized image landmarks `(x, y, z)` in MediaPipe convention.
  - Converted to isotropic width-normalized coordinates `(x, y / aspect_ratio, z)`
    with default `aspect_ratio = 16.0 / 9.0` (1280x720).
  - Left (`slot 0`) and Right (`slot 1`) assignment via 2D dorsal palm chirality,
    invariant to 2D translation and 180-degree image-plane rotation.

Per-frame feature layout (459 floats):
  For each hand `h in (0=Left, 1=Right)` (228 floats):
    - palm-local joint positions:             21 * 3 = 63
    - palm-local causal velocities (1/s):     21 * 3 = 63
    - palm-local causal accelerations (1/s²): 21 * 3 = 63
    - palm-local wrist velocity (palm_w/s):            3   (clamped to [-15, 15])
    - cosine of 15 digit bend angles:                 15
    - joint validity mask:                            21
  Inter-hand wrist vector in mean palm basis:          3
  Total: 2 * 228 + 3 = 459
"""

from __future__ import annotations

import numpy as np

FEATURE_DIM: int = 459
PER_HAND_DIM: int = 228
DEFAULT_ASPECT_RATIO: float = 16.0 / 9.0
DEFAULT_FPS: float = 60.0
DEFAULT_EMA_ALPHA: float = 0.35

# MediaPipe Hands landmark indices
WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17

# 15 digit bend angle triplets (parent, joint, child): 3 joints per 5 fingers
_ANGLE_TRIPLETS: np.ndarray = np.array(
    [
        # Thumb
        [0, 1, 2],
        [1, 2, 3],
        [2, 3, 4],
        # Index
        [0, 5, 6],
        [5, 6, 7],
        [6, 7, 8],
        # Middle
        [0, 9, 10],
        [9, 10, 11],
        [10, 11, 12],
        # Ring
        [0, 13, 14],
        [13, 14, 15],
        [14, 15, 16],
        # Pinky
        [0, 17, 18],
        [17, 18, 19],
        [18, 19, 20],
    ],
    dtype=np.int64,
)


def _to_isotropic(pts: np.ndarray, aspect_ratio: float) -> np.ndarray:
    """Convert normalized image (x, y, z) to isotropic width-normalized coordinates."""
    out = np.asarray(pts, dtype=np.float64).copy()
    out[..., 1] = out[..., 1] / aspect_ratio
    return out


def _dorsal_chirality(hand_iso: np.ndarray) -> float:
    """Compute 2D dorsal palm chirality scalar (invariant to translation & 180° rotation)."""
    v_x = hand_iso[INDEX_MCP] - hand_iso[PINKY_MCP]
    v_y = hand_iso[MIDDLE_MCP] - hand_iso[WRIST]
    return float(v_x[0] * v_y[1] - v_x[1] * v_y[0])


def _palm_basis_from_hand(hand_iso: np.ndarray, hand_slot: int) -> tuple[np.ndarray, float] | None:
    """Compute instantaneous orthonormal palm basis (3, 3) rows [e_x, e_y, e_z] and scale_h."""
    vec_x = hand_iso[INDEX_MCP] - hand_iso[PINKY_MCP]
    scale_h = float(np.linalg.norm(vec_x))
    if not np.isfinite(scale_h) or scale_h < 1e-6:
        return None
    e_x = vec_x / scale_h
    vec_y = hand_iso[MIDDLE_MCP] - hand_iso[WRIST]
    if not np.all(np.isfinite(vec_y)) or np.linalg.norm(vec_y) < 1e-6:
        return None
    # Make e_z consistent across Left/Right hands (flip for Left vs Right dorsal normal)
    raw_z = np.cross(e_x, vec_y)
    if hand_slot == 0:
        raw_z = -raw_z
    z_norm = float(np.linalg.norm(raw_z))
    if not np.isfinite(z_norm) or z_norm < 1e-6:
        return None
    e_z = raw_z / z_norm
    e_y = np.cross(e_z, e_x)
    y_norm = float(np.linalg.norm(e_y))
    if not np.isfinite(y_norm) or y_norm < 1e-6:
        return None
    e_y = e_y / y_norm
    basis = np.stack([e_x, e_y, e_z], axis=0)
    return basis, scale_h


def _orthonormalize_basis(basis: np.ndarray) -> np.ndarray | None:
    """Re-orthonormalize an EMA-blended basis matrix with rows [e_x, e_y, e_z]."""
    e_x = basis[0]
    nx = float(np.linalg.norm(e_x))
    if not np.isfinite(nx) or nx < 1e-6:
        return None
    e_x = e_x / nx
    e_z = np.cross(e_x, basis[1])
    nz = float(np.linalg.norm(e_z))
    if not np.isfinite(nz) or nz < 1e-6:
        return None
    e_z = e_z / nz
    # Preserve sign alignment with previous e_z
    if float(np.dot(e_z, basis[2])) < 0.0:
        e_z = -e_z
    e_y = np.cross(e_z, e_x)
    ny = float(np.linalg.norm(e_y))
    if not np.isfinite(ny) or ny < 1e-6:
        return None
    e_y = e_y / ny
    return np.stack([e_x, e_y, e_z], axis=0)


def _bend_cosines(pts_local: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Compute cosines of the 15 digit bend angles."""
    a = pts_local[_ANGLE_TRIPLETS[:, 0]]
    b = pts_local[_ANGLE_TRIPLETS[:, 1]]
    c = pts_local[_ANGLE_TRIPLETS[:, 2]]
    v1 = b - a
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    denom = n1 * n2
    cos = np.zeros(15, dtype=np.float64)
    ok = (
        valid_mask[_ANGLE_TRIPLETS[:, 0]]
        & valid_mask[_ANGLE_TRIPLETS[:, 1]]
        & valid_mask[_ANGLE_TRIPLETS[:, 2]]
        & (denom > 1e-8)
    )
    if np.any(ok):
        cos[ok] = np.clip(np.sum(v1[ok] * v2[ok], axis=-1) / denom[ok], -1.0, 1.0)
    return cos


class PalmInvariantMotionFeatures:
    """Stateful causal palm-invariant motion feature extractor (459 floats/frame).

    Calling `step()` frame-by-frame produces bit-identical (within float32 tolerance)
    output to `extract()` on the full sequence.
    """

    def __init__(
        self,
        aspect_ratio: float = DEFAULT_ASPECT_RATIO,
        fps: float = DEFAULT_FPS,
        ema_alpha: float = DEFAULT_EMA_ALPHA,
        mirrored: bool = False,
    ) -> None:
        self.aspect_ratio = float(aspect_ratio)
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.ema_alpha = float(ema_alpha)
        self.mirrored = bool(mirrored)
        self.reset()

    def reset(self) -> None:
        """Reset all causal streaming state."""
        self._ema_basis: list[np.ndarray | None] = [None, None]
        self._ema_scale: list[float | None] = [None, None]
        self._prev_wrist_iso: list[np.ndarray | None] = [None, None]
        self._prev_local_pos: list[np.ndarray | None] = [None, None]
        self._prev_local_vel: list[np.ndarray | None] = [None, None]
        self._prev_joint_valid: list[np.ndarray | None] = [None, None]

    def _assign_hands(
        self,
        iso_pts: np.ndarray,
        present: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
        """Assign raw detections to anatomical Left (0) and Right (1) slots."""
        candidates: list[tuple[int, np.ndarray, np.ndarray, float | None]] = []
        for idx in range(iso_pts.shape[0]):
            if not bool(present[idx]):
                continue
            hand = iso_pts[idx]
            jvalid = np.isfinite(hand).all(axis=-1)
            if not jvalid.any():
                continue
            chir: float | None = None
            if jvalid[WRIST] and jvalid[INDEX_MCP] and jvalid[MIDDLE_MCP] and jvalid[PINKY_MCP]:
                c = _dorsal_chirality(hand)
                if abs(c) > 1e-8:
                    chir = -c if self.mirrored else c
            candidates.append((idx, hand, jvalid, chir))

        assigned: list[tuple[np.ndarray, np.ndarray] | None] = [None, None]
        if not candidates:
            return None, None, np.zeros(21, dtype=bool), np.zeros(21, dtype=bool)

        if len(candidates) == 1:
            _, hand, jvalid, chir = candidates[0]
            if chir is not None:
                slot = 0 if chir < 0.0 else 1
            elif jvalid[WRIST] and (
                self._prev_wrist_iso[0] is not None or self._prev_wrist_iso[1] is not None
            ):
                d0 = (
                    float(np.linalg.norm(hand[WRIST] - self._prev_wrist_iso[0]))
                    if self._prev_wrist_iso[0] is not None
                    else float("inf")
                )
                d1 = (
                    float(np.linalg.norm(hand[WRIST] - self._prev_wrist_iso[1]))
                    if self._prev_wrist_iso[1] is not None
                    else float("inf")
                )
                slot = 0 if d0 <= d1 else 1
            else:
                slot = 0
            assigned[slot] = (hand, jvalid)
        else:
            # Two hands: prefer chirality assignment; break ties with wrist continuity.
            c0, c1 = candidates[0], candidates[1]
            s0 = (0 if c0[3] < 0.0 else 1) if c0[3] is not None else None
            s1 = (0 if c1[3] < 0.0 else 1) if c1[3] is not None else None

            if s0 is not None and s1 is not None and s0 != s1:
                assigned[s0] = (c0[1], c0[2])
                assigned[s1] = (c1[1], c1[2])
            else:
                # Continuity tie-breaker
                cost_straight = 0.0
                cost_swap = 0.0
                if self._prev_wrist_iso[0] is not None and c0[2][WRIST] and c1[2][WRIST]:
                    cost_straight += float(np.linalg.norm(c0[1][WRIST] - self._prev_wrist_iso[0]))
                    cost_swap += float(np.linalg.norm(c1[1][WRIST] - self._prev_wrist_iso[0]))
                if self._prev_wrist_iso[1] is not None and c0[2][WRIST] and c1[2][WRIST]:
                    cost_straight += float(np.linalg.norm(c1[1][WRIST] - self._prev_wrist_iso[1]))
                    cost_swap += float(np.linalg.norm(c0[1][WRIST] - self._prev_wrist_iso[1]))
                if cost_straight == 0.0 and cost_swap == 0.0:
                    # Fallback: chirality of whichever is available, else slot 0, 1
                    if s0 == 1 or s1 == 0:
                        assigned[0] = (c1[1], c1[2])
                        assigned[1] = (c0[1], c0[2])
                    else:
                        assigned[0] = (c0[1], c0[2])
                        assigned[1] = (c1[1], c1[2])
                elif cost_straight <= cost_swap:
                    assigned[0] = (c0[1], c0[2])
                    assigned[1] = (c1[1], c1[2])
                else:
                    assigned[0] = (c1[1], c1[2])
                    assigned[1] = (c0[1], c0[2])

        h0 = assigned[0][0] if assigned[0] is not None else None
        h1 = assigned[1][0] if assigned[1] is not None else None
        v0 = assigned[0][1] if assigned[0] is not None else np.zeros(21, dtype=bool)
        v1 = assigned[1][1] if assigned[1] is not None else np.zeros(21, dtype=bool)
        return h0, h1, v0, v1

    def step(self, landmarks_frame: np.ndarray, present_frame: np.ndarray) -> np.ndarray:
        """Extract 459 causal features for a single frame `(2, 21, 3)` + `(2,)`."""
        iso = _to_isotropic(landmarks_frame, self.aspect_ratio)
        present = np.asarray(present_frame, dtype=bool)
        h0, h1, v0, v1 = self._assign_hands(iso, present)
        hands = (h0, h1)
        valids = (v0, v1)

        out = np.zeros(FEATURE_DIM, dtype=np.float32)
        active_bases: list[np.ndarray | None] = [None, None]
        active_wrists: list[np.ndarray | None] = [None, None]
        active_scales: list[float | None] = [None, None]

        for h in range(2):
            offset = h * PER_HAND_DIM
            hand = hands[h]
            jvalid = valids[h]
            if hand is None or not jvalid[WRIST]:
                # Reset prev vel/pos so next arrival has no velocity spike.
                self._prev_local_pos[h] = None
                self._prev_local_vel[h] = None
                self._prev_joint_valid[h] = None
                self._prev_wrist_iso[h] = None
                continue

            # Update EMA palm basis & palm width when MCP anchors are valid
            if jvalid[INDEX_MCP] and jvalid[MIDDLE_MCP] and jvalid[PINKY_MCP]:
                res = _palm_basis_from_hand(hand, h)
                if res is not None:
                    inst_basis, inst_scale = res
                    if self._ema_basis[h] is None:
                        self._ema_basis[h] = inst_basis
                        self._ema_scale[h] = inst_scale
                    else:
                        alpha = self.ema_alpha
                        blended = (1.0 - alpha) * self._ema_basis[h] + alpha * inst_basis
                        ortho = _orthonormalize_basis(blended)
                        self._ema_basis[h] = ortho if ortho is not None else inst_basis
                        self._ema_scale[h] = (1.0 - alpha) * float(
                            self._ema_scale[h]
                        ) + alpha * inst_scale

            basis = self._ema_basis[h]
            scale_h = self._ema_scale[h]
            if basis is None or scale_h is None or scale_h < 1e-6:
                continue

            active_bases[h] = basis
            active_wrists[h] = hand[WRIST]
            active_scales[h] = scale_h

            # Palm-local positions: (21, 3)
            pts_local = np.zeros((21, 3), dtype=np.float64)
            centered = hand[jvalid] - hand[WRIST]
            pts_local[jvalid] = (centered @ basis.T) / scale_h

            # Causal velocities and accelerations (palm-width / s and palm-width / s²)
            vel = np.zeros((21, 3), dtype=np.float64)
            acc = np.zeros((21, 3), dtype=np.float64)
            if self._prev_local_pos[h] is not None and self._prev_joint_valid[h] is not None:
                both = jvalid & self._prev_joint_valid[h]
                vel[both] = (pts_local[both] - self._prev_local_pos[h][both]) / self.dt
                vel = np.clip(vel, -30.0, 30.0)
                if self._prev_local_vel[h] is not None:
                    acc[both] = (vel[both] - self._prev_local_vel[h][both]) / self.dt
                    acc = np.clip(acc, -300.0, 300.0)

            # Palm-local wrist translation velocity (palm-width / s), clamped to [-15, 15]
            wrist_vel = np.zeros(3, dtype=np.float64)
            if self._prev_wrist_iso[h] is not None:
                dw = hand[WRIST] - self._prev_wrist_iso[h]
                wrist_vel = np.clip((dw @ basis.T) / (scale_h * self.dt), -15.0, 15.0)

            # 15 digit bend cosines
            bends = _bend_cosines(pts_local, jvalid)

            # Pack 228 floats
            out[offset : offset + 63] = pts_local.reshape(-1)
            out[offset + 63 : offset + 126] = vel.reshape(-1)
            out[offset + 126 : offset + 189] = acc.reshape(-1)
            out[offset + 189 : offset + 192] = wrist_vel
            out[offset + 192 : offset + 207] = bends
            out[offset + 207 : offset + 228] = jvalid.astype(np.float32)

            self._prev_local_pos[h] = pts_local
            self._prev_local_vel[h] = vel
            self._prev_joint_valid[h] = jvalid
            self._prev_wrist_iso[h] = hand[WRIST].copy()

        # Inter-hand wrist vector (3,) in mean palm basis when both hands are valid
        if (
            active_bases[0] is not None
            and active_bases[1] is not None
            and active_wrists[0] is not None
            and active_wrists[1] is not None
            and active_scales[0] is not None
            and active_scales[1] is not None
        ):
            mean_basis = _orthonormalize_basis(0.5 * (active_bases[0] + active_bases[1]))
            if mean_basis is None:
                mean_basis = active_bases[0]
            mean_scale = 0.5 * (active_scales[0] + active_scales[1])
            dw_lr = active_wrists[1] - active_wrists[0]
            out[456:459] = np.clip((dw_lr @ mean_basis.T) / mean_scale, -20.0, 20.0)

        return out

    def extract(self, landmarks: np.ndarray, hand_present: np.ndarray) -> np.ndarray:
        """Extract causal features for a full sequence `(T, 2, 21, 3)` + `(T, 2)`."""
        self.reset()
        t_len = landmarks.shape[0]
        feats = np.empty((t_len, FEATURE_DIM), dtype=np.float32)
        for t in range(t_len):
            feats[t] = self.step(landmarks[t], hand_present[t])
        return feats


def extract_motion_features(
    landmarks: np.ndarray,
    hand_present: np.ndarray,
    aspect_ratio: float = DEFAULT_ASPECT_RATIO,
    fps: float = DEFAULT_FPS,
    ema_alpha: float = DEFAULT_EMA_ALPHA,
    mirrored: bool = False,
) -> np.ndarray:
    """Stateless convenience wrapper for batch extraction `(T, 459)`."""
    extractor = PalmInvariantMotionFeatures(
        aspect_ratio=aspect_ratio,
        fps=fps,
        ema_alpha=ema_alpha,
        mirrored=mirrored,
    )
    return extractor.extract(landmarks, hand_present)
