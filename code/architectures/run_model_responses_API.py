from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI, RateLimitError, APIConnectionError, APITimeoutError, InternalServerError

from wildfire_paths import project_directory, project_root

ROOT = project_root(__file__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CONDITIONS = ("fresh", "stale", "conflicting")
DENSITIES = ("sparse", "medium", "dense")


def validate_response(payload: object, architecture: str, scenario: dict) -> None:
    if not isinstance(payload, dict):
        raise ValueError("Model reply is not a JSON object")
    if architecture == "A1":
        if "route" not in payload:
            raise ValueError("A1 reply lacks route field")
        route = payload["route"]
        if route is not None and (not isinstance(route, list) or any(type(n) is not int for n in route)):
            raise ValueError("A1 route must be a list of integer nodes or null")
        # evaluator checks if route follows the network and scores its hazard exposure
        return

    roads = payload.get("roads")
    if not isinstance(roads, list):
        raise ValueError("A2 reply lacks roads list")
    evidence = scenario["evidence_text"]
    expected = {(int(u), int(v)) for u, v in re.findall(r"(?m)^- Road (\d+) to (\d+):", evidence)}
    if not expected:
        raise ValueError("No road IDs found in the evidence text")
    seen = set()
    required = {"start", "end", "status", "hazard", "confidence", "age_minutes", "conflict"}
    for road in roads:
        if not isinstance(road, dict) or not required.issubset(road):
            raise ValueError("A2 road is missing required fields")
        u, v = road["start"], road["end"]
        if type(u) is not int or type(v) is not int or (u, v) in seen:
            raise ValueError("Invalid or duplicate A2 road identifier")
        seen.add((u, v))
        if road["status"] not in ("open", "blocked", "unknown"):
            raise ValueError(f"Invalid road status for {(u, v)}")
        h, c, age = road["hazard"], road["confidence"], road["age_minutes"]
        if type(h) is not int or not (0 <= h <= 4):
            raise ValueError(f"Invalid hazard for {(u, v)}")
        if type(c) not in (int, float) or not (0 <= c <= 1):
            raise ValueError(f"Invalid confidence for {(u, v)}")
        if age is not None and (type(age) is not int or age < 0):
            raise ValueError(f"Invalid age for {(u, v)}")
        if type(road["conflict"]) is not bool:
            raise ValueError(f"Invalid conflict flag for {(u, v)}")
    if seen != expected:
        raise ValueError(f"A2 road coverage mismatch. Missing: {sorted(expected-seen)}; extra: {sorted(seen-expected)}")


def request_items(fire_seeds, mode, outputs_root, conditions, densities):
    for seed in dict.fromkeys(fire_seeds):
        fire_dir = outputs_root / f"F{seed}"
        if not (fire_dir / f"F{seed}_ground_truth.json").is_file():
            raise FileNotFoundError(f"Missing fire ground truth: {fire_dir}")
        for condition in conditions:
            for density in densities:
                scenario_dir = fire_dir / f"F{seed}_{condition}_{density}"
                scenario_path = scenario_dir / f"F{seed}_{density}_scenario.json"
                if not scenario_path.is_file():
                    raise FileNotFoundError(f"Missing scenario: {scenario_path}")
                scenario = json.loads(scenario_path.read_text(encoding="utf-8-sig"))
                if scenario.get("scenario_id") != scenario_dir.name:
                    raise ValueError(f"Scenario ID/folder mismatch: {scenario_path}")
                architectures = ("A2",) if mode == "calibration" else ("A1", "A2")
                for arch in architectures:
                    folder = scenario_dir / f"{arch}_prompt_and_evidence"
                    prompt_path = folder / f"{arch}_prompt.txt"
                    if not prompt_path.is_file():
                        raise FileNotFoundError(f"Missing prepared prompt: {prompt_path}")
                    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
                    required_names = set(scenario.get("image_filenames", []))
                    if {p.name for p in images} != required_names:
                        raise ValueError(f"Image mismatch in {folder}. Expected {required_names}, found {[p.name for p in images]}")
                    if not images:
                        raise ValueError(f"No evidence images in {folder}")
                    yield scenario, arch, folder, prompt_path, images


def send(client, model, prompt_path, images):
    content = [{"type": "input_text", "text": prompt_path.read_text(encoding="utf-8-sig")}]
    for path in images:
        mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        content.append({"type": "input_image", "image_url": f"data:{mime};base64,{encoded}", "detail": "auto"})
    for attempt in range(3):
        try:
            return client.responses.create(model=model, input=[{"role": "user", "content": content}])
        except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError):
            if attempt == 2:
                raise
            delay = 2 ** (attempt + 1)
            print(f"  Temporary API error; retrying after {delay}s", flush=True)
            time.sleep(delay)
    raise RuntimeError("Retry loop exhausted")


def log_usage(log_path, scenario_id, arch, model, response):
    usage = response.usage
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scenario_id": scenario_id,
        "architecture": arch,
        "model": model,
        "response_id": response.id,
        "input_tokens": getattr(usage, "input_tokens", None),
        "output_tokens": getattr(usage, "output_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "status": response.status,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run(seeds, mode, model, outputs_root, conditions, densities, limit, dry_run):
    items = list(request_items(seeds, mode, outputs_root, conditions, densities))
    pending = [(scenario, arch, folder, prompt, images) for scenario, arch, folder, prompt, images in items
               if not (folder / f"{arch}_response.json").exists()]
    print(f"Mode={mode}; model={model}; selected={len(items)}; completed={len(items)-len(pending)}; pending={len(pending)}")
    if limit is not None:
        pending = pending[:limit]
        print(f"This run limited to {len(pending)} pending requests")
    if dry_run:
        for scenario, arch, _, _, images in pending:
            print(f"Would send: {scenario['scenario_id']} / {arch} / {len(images)} image(s)")
        return
    if not pending:
        return
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in this terminal")
    client = OpenAI(timeout=120.0, max_retries=0)
    log_path = outputs_root / "api_usage_log.jsonl"
    for i, (scenario, arch, folder, prompt, images) in enumerate(pending, 1):
        output_path = folder / f"{arch}_response.json"
        print(f"[{i}/{len(pending)}] {scenario['scenario_id']} / {arch} ({len(images)} image(s))", flush=True)
        response = send(client, model, prompt, images)
        log_usage(log_path, scenario["scenario_id"], arch, model, response)
        if response.status != "completed":
            raise RuntimeError(f"Response status {response.status}; no parsed response saved")
        raw = response.output_text.strip()
        try:
            parsed = json.loads(raw)
            validate_response(parsed, arch, scenario)
        except (json.JSONDecodeError, ValueError) as exc:
            # keep raw reply for debugging
            invalid = folder / f"{arch}_invalid_response.txt"
            invalid.write_text(raw, encoding="utf-8")
            raise ValueError(f"Response invalid for {scenario['scenario_id']} / {arch}. Saved raw output to {invalid}: {exc}") from exc
        # keep any existing response file.
        with output_path.open("x", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2)
        print(f"  Saved {output_path.name}; tokens={getattr(response.usage, 'total_tokens', '?')}", flush=True)
    print("All selected responses saved.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="+", help="Fire seed numbers")
    parser.add_argument("--mode", choices=["calibration", "evaluation"], required=True)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--limit", type=int, help="Maximum NEW API requests to submit in this run")
    parser.add_argument("--dry-run", action="store_true", help="Preview requests without contacting the API")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--densities", nargs="+", choices=DENSITIES, default=DENSITIES)
    parser.add_argument("--outputs", type=Path, default=project_directory(ROOT, "fire_seed_outputs"))
    args = parser.parse_args()
    if any(s < 0 for s in args.seeds) or (args.limit is not None and args.limit < 1):
        parser.error("Seeds must be nonnegative and --limit must be positive")
    run(args.seeds, args.mode, args.model, args.outputs, args.conditions, args.densities, args.limit, args.dry_run)


if __name__ == "__main__":
    main()
