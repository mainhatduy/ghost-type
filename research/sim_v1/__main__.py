"""Headless generation and the Blender Studio file bridge."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from research.sim_v1.batch import audit, validate_episode
from research.sim_v1.dataset import (
    export_episode,
    generate_dataset,
    generate_episode,
    read_episode,
    replay,
)
from research.sim_v1.noise import CameraNoiseConfig
from research.sim_v1.persona import sample_persona


def from_request(config):
    if "recipe" in config:
        return replay(config["recipe"])
    seed = config.get("seed", 42)
    persona = sample_persona(
        f"studio_{seed}", np.random.default_rng([seed, 11]), config.get("style", "10-finger")
    )
    persona = replace(persona, wpm=config.get("wpm", 65), typo_prob=config.get("typos", 0))
    return generate_episode(
        persona,
        config.get("text", "hello"),
        seed,
        noise_config=CameraNoiseConfig(**config.get("camera", {})),
        motion=config.get("motion"),
        blend=config.get("blend", 0.5),
        shift=config.get("shift", 0),
        edits={int(k): v for k, v in config.get("edits", {}).items()},
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="cmd", required=True)
    one = commands.add_parser("sample")
    one.add_argument("output", type=Path)
    one.add_argument("--config", type=Path, help="Studio request or exported JSON")
    one.add_argument("--name", default="sample")
    run = commands.add_parser("batch")
    run.add_argument("output", type=Path)
    run.add_argument("--config", type=Path)
    run.add_argument("--workers", type=int, default=1)
    check = commands.add_parser("audit")
    check.add_argument("output", type=Path)
    check.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    if args.cmd == "audit":
        manifest, stats = audit(args.output, check_replay=args.replay)
        if manifest != json.loads((args.output / "manifest.json").read_text()):
            raise ValueError("Manifest mismatch")
        print(json.dumps(stats, indent=2))
        return
    config = json.loads(args.config.read_text()) if args.config else {}
    if args.cmd == "batch":
        generate_dataset(args.output, workers=args.workers, **config)
        print((args.output / "report.json").read_text())
    else:
        episode = from_request(config)
        _, path = export_episode(episode, args.output, args.name)
        validate_episode(*read_episode(path))
        print(path.resolve())


if __name__ == "__main__":
    main()
