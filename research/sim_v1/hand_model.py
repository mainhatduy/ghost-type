"""Canonical 21-joint MediaPipe hand skeleton with palm-width scaling & exact IK."""

from __future__ import annotations

import numpy as np

# MediaPipe Hands 21-landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

# Ordered per-digit: (THUMB, INDEX, MIDDLE, RING, PINKY)
FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
DIGIT_JOINTS: tuple[tuple[int, int, int, int], ...] = (
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)

# All 20 anatomical bone edges (parent, child)
BONE_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (0, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (0, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
)

# Phalanx proportions relative to palm_width (85 mm reference)
_PHALANX_RATIOS = np.array(
    [
        [0.36, 0.30, 0.24],  # Thumb: CMC-MCP, MCP-IP, IP-TIP
        [0.44, 0.27, 0.20],  # Index
        [0.49, 0.30, 0.22],  # Middle
        [0.45, 0.28, 0.20],  # Ring
        [0.36, 0.22, 0.17],  # Pinky
    ],
    dtype=np.float64,
)

# Base abduction angles in palm plane (sign flipped for left vs right)
_BASE_SPLAY = np.array([0.33, 0.08, 0.0, -0.07, -0.15], dtype=np.float64)

# Slight downward palm tilt toward keyboard surface
BASE_EULER_L = np.array([-0.08, 0.04, -0.05], dtype=np.float64)
BASE_EULER_R = np.array([-0.08, -0.04, 0.05], dtype=np.float64)


def _euler_xyz_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Build 3x3 rotation matrix from roll (x), pitch (y), yaw (z) in radians."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


class HandSkeleton:
    """21-joint MediaPipe hand model with fixed bone lengths and 3-link finger IK."""

    def __init__(self, hand_id: int, palm_width: float = 0.085) -> None:
        if hand_id not in (0, 1):
            raise ValueError(f"hand_id must be 0 (left) or 1 (right), got {hand_id}")
        self.hand_id = hand_id
        self.palm_width = float(palm_width)
        self.palm_length = 1.12 * self.palm_width

        # Sign: left hand (+1) has thumb on +x (right), right hand (-1) has thumb on -x (left)
        sign = 1.0 if hand_id == 0 else -1.0

        # MCP/CMC offsets in palm-local frame (wrist at origin, +y forward, +z up)
        self.mcp_offsets = np.array(
            [
                [sign * 0.36 * self.palm_width, 0.30 * self.palm_length, -0.006],  # Thumb CMC
                [sign * 0.35 * self.palm_width, 0.95 * self.palm_length, 0.0],  # Index MCP
                [sign * 0.10 * self.palm_width, 1.00 * self.palm_length, 0.0],  # Middle MCP
                [-sign * 0.15 * self.palm_width, 0.95 * self.palm_length, 0.0],  # Ring MCP
                [-sign * 0.40 * self.palm_width, 0.85 * self.palm_length, 0.0],  # Pinky MCP
            ],
            dtype=np.float64,
        )
        self.phalanx_lengths = _PHALANX_RATIOS * self.palm_width
        self.base_splay = -sign * _BASE_SPLAY

    def canonical_bone_lengths(self) -> np.ndarray:
        """Return exact expected lengths (meters) for all 20 BONE_EDGES."""
        lengths = np.empty(len(BONE_EDGES), dtype=np.float64)
        for d in range(5):
            base_idx = d * 4
            lengths[base_idx] = float(np.linalg.norm(self.mcp_offsets[d]))
            lengths[base_idx + 1] = float(self.phalanx_lengths[d, 0])
            lengths[base_idx + 2] = float(self.phalanx_lengths[d, 1])
            lengths[base_idx + 3] = float(self.phalanx_lengths[d, 2])
        return lengths

    def _solve_finger_ik(
        self,
        digit: int,
        mcp_local: np.ndarray,
        target_local: np.ndarray,
        blend: float = 0.0,
        curl: float = 0.35,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve 3-link finger joint positions in palm-local frame with exact bone lengths."""
        l1, l2, l3 = self.phalanx_lengths[digit]
        l_total = float(l1 + l2 + l3)

        d_vec = target_local - mcp_local
        # Abduction angle in palm (x, y) plane relative to +y (forward)
        raw_yaw = float(np.arctan2(-d_vec[0], max(d_vec[1], 1e-5)))
        max_abduct = 0.75 if digit == 0 else 0.38
        yaw = float(
            np.clip(
                raw_yaw, self.base_splay[digit] - max_abduct, self.base_splay[digit] + max_abduct
            )
        )

        # Unit forward vector in abducted sagittal plane
        r_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=np.float64)
        r_target = float(d_vec[0] * r_dir[0] + d_vec[1] * r_dir[1])
        z_target = float(d_vec[2])

        dist = float(np.hypot(r_target, z_target))
        dist = float(np.clip(dist, 0.35 * l_total, 0.996 * l_total))

        # Bisection for flexion q2 (with tendon-coupled q3 = 0.65 * q2) so ||tip - mcp|| == dist
        lo, hi = 0.02, 2.05
        for _ in range(16):
            mid = 0.5 * (lo + hi)
            q3_m = 0.65 * mid
            px = l1 + l2 * np.cos(mid) + l3 * np.cos(mid + q3_m)
            py = l2 * np.sin(mid) + l3 * np.sin(mid + q3_m)
            if np.hypot(px, py) > dist:
                lo = mid
            else:
                hi = mid

        q2 = 0.5 * (lo + hi)
        q3 = 0.65 * q2
        p1_x = l1
        p2_x = p1_x + l2 * np.cos(q2)
        p2_y = l2 * np.sin(q2)
        p3_x = p2_x + l3 * np.cos(q2 + q3)
        p3_y = p2_y + l3 * np.sin(q2 + q3)

        # Rotate 2D chain in (r, -z) plane to align p3 with (r_target, -z_target)
        phi = float(np.arctan2(p3_y, p3_x))
        theta = float(np.arctan2(-z_target, max(r_target, 1e-5)))
        q1 = theta - phi
        # Interpolate rotations before forward kinematics, never landmark positions.
        if blend:
            flex1, flex2 = self._curl_angles(digit, curl)
            q1 += blend * (flex1 - q1)
            q2 += blend * (flex2 - q2)
            q3 = 0.65 * q2

        c1, s1 = np.cos(q1), np.sin(q1)
        c12, s12 = np.cos(q1 + q2), np.sin(q1 + q2)
        c123, s123 = np.cos(q1 + q2 + q3), np.sin(q1 + q2 + q3)

        pip = mcp_local + l1 * (c1 * r_dir + np.array([0.0, 0.0, -s1]))
        dip = pip + l2 * (c12 * r_dir + np.array([0.0, 0.0, -s12]))
        tip = dip + l3 * (c123 * r_dir + np.array([0.0, 0.0, -s123]))
        return pip, dip, tip

    @staticmethod
    def _curl_angles(digit: int, curl: float) -> tuple[float, float]:
        c = float(np.clip(curl, 0.0, 1.0))
        if digit == 0:
            return 0.08 + 0.25 * c, 0.15 + 0.45 * c
        return 0.12 + 0.35 * c, 0.25 + 0.85 * c

    def _forward_finger_curl(
        self,
        digit: int,
        mcp_local: np.ndarray,
        curl: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute idle/hover finger joint positions from normalized curl in [0, 1]."""
        l1, l2, l3 = self.phalanx_lengths[digit]
        yaw = float(self.base_splay[digit])
        r_dir = np.array([-np.sin(yaw), np.cos(yaw), 0.0], dtype=np.float64)

        q1, q2 = self._curl_angles(digit, curl)
        q3 = 0.65 * q2

        c1, s1 = np.cos(q1), np.sin(q1)
        c12, s12 = np.cos(q1 + q2), np.sin(q1 + q2)
        c123, s123 = np.cos(q1 + q2 + q3), np.sin(q1 + q2 + q3)

        pip = mcp_local + l1 * (c1 * r_dir + np.array([0.0, 0.0, -s1]))
        dip = pip + l2 * (c12 * r_dir + np.array([0.0, 0.0, -s12]))
        tip = dip + l3 * (c123 * r_dir + np.array([0.0, 0.0, -s123]))
        return pip, dip, tip

    def solve_pose(
        self,
        wrist_pos: np.ndarray,
        wrist_euler: np.ndarray,
        finger_targets: np.ndarray | None = None,
        finger_curls: np.ndarray | None = None,
        blend: float = 0.0,
    ) -> np.ndarray:
        """Compute 21x3 world landmark coordinates for a single frame.

        Args:
            wrist_pos: (3,) world position of wrist.
            wrist_euler: (3,) roll, pitch, yaw in radians.
            finger_targets: optional (5, 3) world target positions; NaN entries use curl.
            finger_curls: optional (5,) curl values in [0, 1] for non-targeted fingers.
        """
        rot = _euler_xyz_to_matrix(
            float(wrist_euler[0]),
            float(wrist_euler[1]),
            float(wrist_euler[2]),
        )
        rot_inv = rot.T
        joints_local = np.zeros((21, 3), dtype=np.float64)

        curls = (
            np.full(5, 0.35, dtype=np.float64)
            if finger_curls is None
            else np.asarray(finger_curls, dtype=np.float64)
        )

        for d in range(5):
            mcp_idx, pip_idx, dip_idx, tip_idx = DIGIT_JOINTS[d]
            mcp_local = self.mcp_offsets[d]
            joints_local[mcp_idx] = mcp_local

            use_ik = finger_targets is not None and not np.any(np.isnan(finger_targets[d]))
            if use_ik:
                assert finger_targets is not None
                target_local = rot_inv @ (finger_targets[d] - wrist_pos)
                pip, dip, tip = self._solve_finger_ik(d, mcp_local, target_local, blend, curls[d])
            else:
                pip, dip, tip = self._forward_finger_curl(d, mcp_local, float(curls[d]))

            joints_local[pip_idx] = pip
            joints_local[dip_idx] = dip
            joints_local[tip_idx] = tip

        return (joints_local @ rot.T) + wrist_pos[None, :]

    def resting_tip_offsets(
        self,
        wrist_euler: np.ndarray,
        curl: float = 0.35,
    ) -> np.ndarray:
        """Return (5, 3) resting fingertip positions relative to wrist in world frame."""
        curls = np.full(5, float(curl), dtype=np.float64)
        pose = self.solve_pose(np.zeros(3, dtype=np.float64), wrist_euler, finger_curls=curls)
        return pose[list(FINGERTIP_INDICES)]
