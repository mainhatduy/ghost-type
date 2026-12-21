"""Diagnostic CLI script comparing 10-finger vs 6-finger kinematic trajectories."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from research.sim_v1.dataset import generate_episode  # noqa: E402
from research.sim_v1.hand_model import FINGERTIP_INDICES  # noqa: E402
from research.sim_v1.keyboard import VirtualKeyboard  # noqa: E402
from research.sim_v1.persona import FINGER_NAMES, finger_to_hand_digit, sample_persona  # noqa: E402

DEFAULT_PANGRAM = "the quick brown fox jumps over the lazy dog."


def render_comparison(
    output_path: str | Path,
    text: str = DEFAULT_PANGRAM,
    seed: int = 1234,
) -> Path:
    """Generate and save a side-by-side 10-finger vs 6-finger diagnostic PNG."""
    rng_10 = np.random.default_rng(seed)
    rng_6 = np.random.default_rng(seed + 1)

    p10 = sample_persona("vis_10f", rng_10, style_bucket="10-finger")
    p6 = sample_persona("vis_6f", rng_6, style_bucket="6-finger")

    ep10 = generate_episode(p10, text=text, seed=seed + 10, split="val", add_noise=False)
    ep6 = generate_episode(p6, text=text, seed=seed + 20, split="val", add_noise=False)

    fig, axes = plt.subplots(3, 2, figsize=(15, 11), constrained_layout=True)
    fig.suptitle(
        f"GhostType sim_v1 Diagnostic: 10-Finger vs 6-Finger\nText: {text!r}",
        fontsize=13,
        fontweight="bold",
    )

    episodes = [
        (ep10, f"10-Finger ({sum(ep10.active_fingers)} active, {p10.wpm:.0f} WPM)"),
        (ep6, f"6-Finger ({sum(ep6.active_fingers)} active, {p6.wpm:.0f} WPM)"),
    ]
    canon_keys = VirtualKeyboard.all_canonical_keys()
    cmap = plt.get_cmap("tab10")

    for col, (ep, title) in enumerate(episodes):
        times = np.arange(ep.landmarks.shape[0], dtype=np.float64) / float(ep.fps)

        # Row 0: Fingertip z-trajectories + keystroke press markers
        ax_z = axes[0, col]
        for f_id in range(10):
            if not ep.active_fingers[f_id]:
                continue
            hand, digit = finger_to_hand_digit(f_id)
            tip_idx = FINGERTIP_INDICES[digit]
            z_vals = ep.landmarks[:, hand, tip_idx, 2] * 1000.0  # mm
            ax_z.plot(times, z_vals, label=FINGER_NAMES[f_id], color=cmap(f_id), linewidth=1.1)

        for ev in ep.key_events:
            t_p = ev.frame_press / float(ep.fps)
            ax_z.axvline(t_p, color="gray", alpha=0.22, linewidth=0.7)
            ax_z.scatter([t_p], [0.0], color=cmap(ev.finger_id), s=18, zorder=5)

        ax_z.axhline(0.0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
        ax_z.set_title(f"{title} — Fingertip Z (mm)")
        ax_z.set_xlabel("Time (s)")
        ax_z.set_ylabel("Z height (mm)")
        ax_z.legend(loc="upper right", fontsize=7, ncol=2)

        # Row 1: Active finger usage counts
        ax_cnt = axes[1, col]
        counts = np.zeros(10, dtype=int)
        for ev in ep.key_events:
            counts[ev.finger_id] += 1
        colors = [cmap(i) if ep.active_fingers[i] else "#cccccc" for i in range(10)]
        ax_cnt.bar(range(10), counts, color=colors)
        ax_cnt.set_xticks(range(10))
        ax_cnt.set_xticklabels(FINGER_NAMES, rotation=35, ha="right", fontsize=8)
        ax_cnt.set_ylabel("Keystrokes")
        ax_cnt.set_title(
            f"Finger Usage (Used: {int(np.sum(counts > 0))}/{sum(ep.active_fingers)} active)"
        )

        # Row 2: 2D tap landing points in normalized virtual keyboard coordinates
        ax_xy = axes[2, col]
        for tok, (kx, ky) in canon_keys.items():
            ax_xy.scatter([kx], [ky], marker="s", s=110, facecolors="none", edgecolors="#bbbbbb")
            label = "SPC" if tok == "space" else ("BS" if tok == "backspace" else tok)
            ax_xy.text(kx, ky, label, ha="center", va="center", fontsize=6.5, color="#666666")

        for ev in ep.key_events:
            ax_xy.scatter(
                [ev.rel_x],
                [ev.rel_y],
                color=cmap(ev.finger_id),
                s=34,
                alpha=0.85,
                edgecolors="black",
                linewidths=0.4,
                zorder=4,
            )
        ax_xy.set_xlim(-0.08, 1.08)
        ax_xy.set_ylim(-0.12, 1.12)
        ax_xy.set_xlabel("Normalized rel_x")
        ax_xy.set_ylabel("Normalized rel_y")
        ax_xy.set_title("2D Tap Landing Points (Normalized QWERTY)")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize GhostType sim_v1 trajectories.")
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/sim_v1_sanity.png",
        help="Output PNG path.",
    )
    parser.add_argument("--seed", type=int, default=1234, help="Random seed.")
    args = parser.parse_args()
    out = render_comparison(output_path=args.output, seed=args.seed)
    print(f"Wrote diagnostic plot to {out.resolve()}")


if __name__ == "__main__":
    main()
