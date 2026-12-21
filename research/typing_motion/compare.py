"""Controlled, participant-disjoint motion comparison, on physical keyboard clips."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from research.sim_v1.dataset import KeyEvent, write_json
from research.sim_v1.keyboard import KeyboardTransform, VirtualKeyboard
from research.sim_v1.kinematics import simulate_trajectory
from research.sim_v1.persona import plan_keystrokes, sample_persona
from research.typing_motion.synthesis import CREDIT, TIPS, library, synthesize

DONOR = "221357"
REFERENCES = ("915322", "216367", "106194", "173269")


def compare_clip(a, i, donor):
    ix = np.flatnonzero(a["phrase"] == i)
    tokens = a["token"][ix]
    text = "".join({"space": " ", "backspace": "\b"}.get(k, k) for k in tokens)
    start = int(a["frame"][ix[0]]) - 64
    peaks = np.rint((a["frame"][ix] - start) / 4).astype(int)
    persona = replace(
        sample_persona("matched", np.random.default_rng(17), "10-finger"),
        typo_prob=0,
        keyboard_transform=KeyboardTransform(),
        tap_jitter_std=0,
    )
    keyboard = VirtualKeyboard()
    base = plan_keystrokes(persona, keyboard, text, np.random.default_rng(17))
    edits = {}
    events = []
    for j, (idx, t) in enumerate(zip(ix, peaks, strict=True)):
        t = int(t)
        f = int(a["finger"][idx])
        edits[j] = dict(frame_press=t - 1, finger_id=f)
        base[j] = replace(base[j], t_press=(t - 1) / 60, t_release=(t + 1) / 60)
        events.append(KeyEvent(t - 1, t + 1, str(tokens[j]), f, 0, 0, j, t))
    try:
        planned = plan_keystrokes(
            persona, keyboard, text, np.random.default_rng(17), edits=edits, original=base
        )
    except ValueError as exc:
        if "first feasible" in str(exc):
            return None
        raise
    old = simulate_trajectory(persona, planned)[0]
    ref = a["world"][start : start + 4 * len(old) : 4]
    if len(ref) != len(old):
        return None
    new, trace = synthesize(donor, events, len(old), persona, 17)
    return (ref, old, new), events, trace


def metrics(x, ref):
    rel = x - x[:, :, :1]
    rel_ref = ref - ref[:, :, :1]

    def norm(v):
        return np.linalg.norm(v, axis=-1)

    tip_v = norm(np.diff(rel[:, :, TIPS], axis=0)) * 60
    # Measure angular change of the palm normal independently of translations.
    normal = np.cross(rel[:, :, 5], rel[:, :, 17])
    normal /= norm(normal)[..., None]
    rot = np.degrees(np.arccos(np.clip(np.sum(normal[1:] * normal[:-1], axis=-1), -1, 1))) * 60
    # PIP excursion per digit (thumb excluded) and non-striking joint movement.
    pip = x[:, :, 6::4]
    v1 = pip - x[:, :, 5::4]
    v2 = x[:, :, 7::4] - pip
    bend = np.degrees(np.arccos(np.clip((v1 * v2).sum(-1) / (norm(v1) * norm(v2)), -1, 1)))
    excursion = np.percentile(bend, 95, axis=0) - np.percentile(bend, 5, axis=0)
    return dict(
        mean_pip_excursion_deg=excursion.mean(),
        wrist_relative_error_mm=1000 * norm(rel[:, :, 1:] - rel_ref[:, :, 1:]).mean(),
        wrist_speed_mm_s=1000 * 60 * norm(np.diff(x[:, :, 0], axis=0)).mean(),
        mean_palm_deg_s=rot.mean(),
        mean_relative_tip_mm_s=1000 * tip_v.mean(),
        relative_tip_p95_mm_s=1000 * np.percentile(tip_v, 95),
        tip_accel_p95_m_s2=3600 * np.percentile(norm(np.diff(x[:, :, TIPS], n=2, axis=0)), 95),
    )


def run(out, limit):
    out.mkdir(exist_ok=True, parents=True)
    donor = library(DONOR)
    rows = []
    skipped = []
    for uid in REFERENCES:
        a = library(uid)
        for phrase in np.unique(a["phrase"])[:limit]:
            pair = compare_clip(a, phrase, donor)
            if pair is None:
                skipped.append([uid, int(phrase)])
                continue
            poses, events, trace = pair
            if uid == REFERENCES[0] and phrase == 0:
                np.savez_compressed(
                    out / "comparison.npz",
                    reference=poses[0],
                    old=poses[1],
                    new=poses[2],
                    credit=CREDIT,
                )
                write_json(
                    out / "comparison.json",
                    dict(
                        uid=uid,
                        phrase=0,
                        donor=DONOR,
                        events=[asdict(e) for e in events],
                        windows=trace,
                        credit=CREDIT,
                    ),
                )
            # Remove common lead and tail. Average per clip so pauses in long clips do not dominate.
            ref = poses[0][12:-12].astype(float)
            row = dict(
                uid=uid,
                phrase=int(phrase),
                events=len(events),
                exact=sum(
                    w["source_token"] == e.token and not w["mirrored"]
                    for w, e in zip(trace, events, strict=True)
                ),
            )
            for name, pose in zip(("reference", "old", "new"), poses, strict=True):
                row[name] = metrics(pose[12:-12].astype(float), ref)
            rows.append(row)
    report = dict(
        donor=DONOR,
        credit=CREDIT,
        clips=len(rows),
        skipped=skipped,
        events=sum(r["events"] for r in rows),
        exact=sum(r["exact"] for r in rows),
    )
    for name in ("reference", "old", "new"):
        report[name] = {
            k: round(float(np.mean([r[name][k] for r in rows])), 3) for k in rows[0][name]
        }
    print(report)
    write_json(out / "metrics.json", dict(**report, per_clip=rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("outputs/mocap"))
    cli.add_argument("--limit", type=int, default=50)
    args = cli.parse_args()
    run(args.output, args.limit)
