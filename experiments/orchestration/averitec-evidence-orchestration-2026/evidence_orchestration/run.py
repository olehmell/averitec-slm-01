"""Serve the model and run a profile of config.yaml over prepared per-claim corpora.

    uv run python -m evidence_orchestration.run serve --profile heldout_shared --adapters adapters/
    uv run python -m evidence_orchestration.run episodes --profile heldout_levels --inputs corpora/group02 --out runs/group02

`serve` starts SGLang (installed separately, see README) with the profile's arguments and the converted adapters.
`episodes` runs every level of the profile on every claim, then the claim-only control when the profile asks for it,
and writes records/<claim>/<level>.json and claim_only/<claim>.json. Finished records are kept, so a run resumes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

from . import claim_only
from .controller import Episode, Limits
from .corpus import Corpus
from .harness import run_case
from .sglang_model import SGLangModel

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def load_profile(name: str) -> dict:
    config = yaml.safe_load(CONFIG.read_text())
    profile = config["profiles"][name]
    limits = {**config["limits"], **profile.get("limits", {})}
    model = dict(config["model"], **({"role_adapters": profile["role_adapters"]} if profile.get("role_adapters") else {}))
    return {"name": name, "seed": config["seed"], "model": model, "limits": limits, "levels": profile["levels"],
            "claim_only": profile.get("claim_only", False), "concurrency": config["concurrent_episodes"],
            "thinking_prefix": config["thinking_prefix"], "server": config["server"], "profile": profile}


def server_command(profile: dict, adapters: Path | None, port: int) -> list[str]:
    args = list(profile["server"]["args"])
    for flag, value in profile["profile"].get("server_args", {}).items():
        args[args.index(flag) + 1] = value
    model = profile["model"]
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", model["id"], "--revision",
               model["revision"], "--host", "127.0.0.1", "--port", str(port), "--random-seed", str(profile["seed"]), *args]
    names = profile["profile"].get("adapters", [])
    if names:
        if adapters is None:
            raise SystemExit("this profile serves adapters: pass --adapters with the converted adapter folders")
        command += [*profile["server"]["lora_args"], "--max-loras-per-batch", str(profile["profile"]["max_loras_per_batch"]),
                    "--lora-paths", *[f"{n}={adapters / n}" for n in names]]
    return command


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=1))
    temporary.replace(path)


def episode(case_dir: Path, level: str, profile: dict, base_url: str, out: Path) -> dict:
    target = out / "records" / case_dir.name / f"{level}.json"
    if target.is_file():
        return json.loads(target.read_text())
    case = json.loads((case_dir / "case.json").read_text())
    limits = replace(Limits(), **profile["limits"])
    model = SGLangModel(base_url, profile["model"], out / "receipts" / case_dir.name / level, profile["seed"])
    ep = Episode(case, Corpus(case_dir / "bundle", limits.visible_results), model, limits, level)
    model.deadline = ep.started + limits.wall_seconds
    record = run_case(level, ep, profile["thinking_prefix"])
    write_json(target, record)
    return record


def episodes(profile: dict, inputs: Path, out: Path, base_url: str) -> None:
    case_ids = json.loads((inputs / "inputs.json").read_text())["case_ids"]
    # Slots run in claim order at the server's concurrency, so each claim finishes its levels together.
    slots = [(inputs / c, level) for c in case_ids for level in profile["levels"]]
    with ThreadPoolExecutor(profile["concurrency"]) as pool:
        for record in pool.map(lambda s: episode(*s, profile, base_url, out), slots):
            print(json.dumps({"case_id": record["case_id"], "level": record["arm"], "status": record["status"]}),
                  flush=True)
    if profile["claim_only"]:
        def control(case_id: str) -> None:
            target = out / "claim_only" / f"{case_id}.json"
            if not target.is_file():
                case = json.loads((inputs / case_id / "case.json").read_text())
                write_json(target, claim_only.verdict(case, base_url, profile, out / "receipts" / case_id))

        with ThreadPoolExecutor(profile["concurrency"]) as pool:
            list(pool.map(control, case_ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--profile", required=True)
    serve.add_argument("--adapters", type=Path, help="folder with one converted adapter per name (evidence_orchestration.lora)")
    serve.add_argument("--port", type=int, default=30000)
    run = sub.add_parser("episodes")
    run.add_argument("--profile", required=True)
    run.add_argument("--inputs", type=Path, required=True, help="output folder of evidence_orchestration.prepare")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--server", default="http://127.0.0.1:30000")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.command == "serve":
        command = server_command(profile, args.adapters, args.port)
        print(" ".join(command), flush=True)
        sys.exit(subprocess.call(command, env={**os.environ, **profile["server"]["env"]}))
    episodes(profile, args.inputs, args.out, args.server)


if __name__ == "__main__":
    main()
