"""Generate a separate diagnostic set with one or more recording sources."""

import argparse
from pathlib import Path

import numpy as np

from research.sim_v1.__main__ import from_request
from research.sim_v1.batch import PROMPTS, validate_episode
from research.sim_v1.dataset import export_episode, read_episode, write_json
from research.typing_motion.synthesis import CREDIT


def build(root, sources, prompts, seed):
    entries = []
    for uid in sources:
        for style in (2, 4, 6, 8, 10):
            for i, text in enumerate(prompts):
                sample_seed = seed + len(entries)
                rng = np.random.default_rng(sample_seed)
                config = dict(
                    text=text,
                    style=f"{style}-finger",
                    motion=uid,
                    seed=sample_seed,
                    wpm=int(rng.integers(38, 96)),
                    blend=float(rng.uniform(0.15, 0.95)),
                )
                ep = from_request(config)
                _, path = export_episode(ep, root, f"hwt_{uid}_{style:02d}_{i:04d}")
                meta, arrays = read_episode(path)
                validate_episode(meta, arrays)
                trace = meta["recipe"]["reference"]["windows"]
                matched = sum(
                    w["source_token"] == e.token and not w["mirrored"]
                    for w, e in zip(trace, ep.key_events, strict=True)
                )
                entries.append(
                    dict(
                        source=uid,
                        json=str(path.relative_to(root)),
                        style=style,
                        sha256=meta["sha256"],
                        events=len(ep.key_events),
                        exact=matched,
                        frames=meta["num_frames"],
                    )
                )
    report = {key: sum(item[key] for item in entries) for key in ("events", "exact", "frames")}
    report.update(episodes=len(entries), credit=CREDIT)
    write_json(root / "research" / "index.json", dict(**report, items=entries))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sources", nargs="+", default=["221357"])
    parser.add_argument("--prompts", type=Path, help="UTF-8 text, one English prompt per line")
    parser.add_argument("--seed", type=int, default=250)
    args = parser.parse_args()
    prompts = (
        args.prompts.read_text(encoding="utf8").splitlines() if args.prompts else PROMPTS["train"]
    )
    build(args.root, args.sources, prompts, args.seed)
