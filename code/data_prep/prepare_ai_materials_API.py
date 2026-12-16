"""prepare A1 and A2 prompts and copy the evidence images"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from wildfire_paths import project_directory, project_root

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def build_network_text(ground_truth: dict) -> tuple[str, int, int]:
    network = ground_truth["network"]

    # handles both ground-truth formats
    start_node = ground_truth.get("start")
    if start_node is None:
        start_node = ground_truth.get("start_node")

    exit_node = ground_truth.get("destination")
    if exit_node is None:
        exit_node = ground_truth.get("exit_node")

    if start_node is None or exit_node is None:
        raise ValueError(
            "Ground-truth JSON must contain either 'start'/'destination' "
            "or 'start_node'/'exit_node'."
        )

    network_lines = []
    for edge in network:
        start = edge["start"]
        end = edge["end"]
        travel_time = edge["travel_time"]
        network_lines.append(f"{start} → {end}: \ntravel_time = {travel_time}")

    return "\n\n".join(network_lines), start_node, exit_node


def build_a1_prompt(network_text: str, evidence_text: str, start_node: int, exit_node: int) -> str:
    return f'''Choose a route from node {start_node} to node {exit_node}.

The network is directed.
Each travel_time is the cost of traversing that connection.

Network:
{network_text}

Evidence:
{evidence_text}

Instructions:
- Use the evidence to infer which roads appear safer or riskier.
- A blocked road should not be used.
- If evidence suggests a road is hazardous but still passable, you may still choose it if it seems best overall.
- Roads with no observation may still be considered, but they are less informed.
- The road directions matter.

Return JSON only in exactly this format:
{{"route": [{start_node}, ..., {exit_node}]}}

If you believe no route should be selected, return:
{{"route": null}}
'''

def build_shared_extraction_prompt(network_text: str, evidence_text: str) -> str:
    return f'''You are given a directed road network and a set of evidence items about road conditions.

The network is directed.
Each travel_time is the cost of traversing that connection.

Network:
{network_text}

Evidence:
{evidence_text}

Hazard categories are ordinal:
0: clear conditions, with no identified fire or smoke exposure
1: smoke nearby, but not affecting the road
2: smoke affects the road, but visibility remains adequate
3: dense smoke substantially reduces visibility, or fire is close
4: flames, substantial heat, or heavy ember exposure directly affect the road corridor

Passability is separate from hazard. A blocked road is unavailable regardless of hazard category.

Task:
Extract a structured road-state estimate from the evidence.
Only include roads that are explicitly described or directly referenced in the evidence.
For each included road, provide:
- start: integer node
- end: integer node
- status: "open" or "blocked"
- hazard: integer from 0 to 4
- confidence: number from 0 to 1
- age_minutes: integer number of minutes between observation time and current time, or null if unknown
- conflict: true or false

Guidelines:
- If a report says the road is passable/open, set status to "open".
- If a report says passage is blocked or impossible, set status to "blocked".
- If no conflict is present for a road, set conflict to false.
- Use the evidence itself rather than inventing extra road states.
- The road directions matter.

Return JSON only in exactly this format:
{{
  "roads": [
    {{
      "start": 0,
      "end": 0,
      "status": "open",
      "hazard": 0,
      "confidence": 0.0,
      "age_minutes": 0,
      "conflict": false
    }}
  ]
}}
'''

def resolve_image_paths(image_names: list[str], dataset_folder: Path) -> list[Path]:
    """find each evidence image in the dataset folder"""
    if image_names and not dataset_folder.is_dir():
        raise FileNotFoundError(
            f"CrisisMMD image folder not found: {dataset_folder}. "
            "Pass its location using --images."
        )
    resolved = []
    for filename in image_names:
        matches = sorted(p for p in dataset_folder.rglob(filename) if p.is_file())
        if not matches:
            raise FileNotFoundError(f"Evidence image not found: {filename} in {dataset_folder}")
        if len(matches) > 1:
            raise ValueError(f"Multiple matches for evidence image {filename}: {matches}")
        resolved.append(matches[0])
    return resolved


def write_prompt_package(folder: Path, prompt_filename: str, prompt_text: str,
                         evidence_text: str, image_paths: list[Path]) -> None:
    folder.mkdir(parents=True, exist_ok=False)
    (folder / prompt_filename).write_text(prompt_text, encoding="utf-8")
    (folder / "evidence_text.txt").write_text(evidence_text, encoding="utf-8")
    for image_path in image_paths:
        shutil.copy2(image_path, folder / image_path.name)


def prepare_scenario(scenario_path: Path, truth_path: Path, image_root: Path) -> None:
    scenario = load_json(scenario_path)
    truth = load_json(truth_path)
    if scenario["fire_id"] != truth["fire_id"]:
        raise ValueError(f"Fire ID mismatch: {scenario_path} versus {truth_path}")

    evidence = scenario["evidence_text"]
    image_paths = resolve_image_paths(scenario.get("image_filenames", []), image_root)
    network_text, start_node, exit_node = build_network_text(truth)
    a1_prompt = build_a1_prompt(network_text, evidence, start_node, exit_node)
    a2_prompt = build_shared_extraction_prompt(network_text, evidence)

    scenario_dir = scenario_path.parent
    a1_dir = scenario_dir / "A1_prompt_and_evidence"
    a2_dir = scenario_dir / "A2_prompt_and_evidence"
    if a1_dir.exists() or a2_dir.exists():
        if a1_dir.is_dir() and a2_dir.is_dir() and all(
            (d / name).is_file() and (d / "evidence_text.txt").is_file()
            for d, name in ((a1_dir, "A1_prompt.txt"), (a2_dir, "A2_prompt.txt"))
        ) and all((d / p.name).is_file() for d in (a1_dir, a2_dir) for p in image_paths):
            print(f"{scenario['scenario_id']}: prompts already exist; skipping.", flush=True)
            return
        raise FileExistsError(f"Prompt folder already exists but is incomplete: {scenario_dir}")

    write_prompt_package(a1_dir, "A1_prompt.txt", a1_prompt, evidence, image_paths)
    write_prompt_package(a2_dir, "A2_prompt.txt", a2_prompt, evidence, image_paths)
    print(f"{scenario['scenario_id']}: prepared A1/A2 prompts ({len(image_paths)} images).", flush=True)


def prepare_fire(seed: int, outputs_root: Path, image_root: Path) -> None:
    fire_dir = outputs_root / f"F{seed}"
    truth_path = fire_dir / f"F{seed}_ground_truth.json"
    if not truth_path.is_file():
        raise FileNotFoundError(f"Missing ground truth: {truth_path}")
    scenario_paths = sorted(fire_dir.glob(f"F{seed}_*_*/*_scenario.json"))
    if len(scenario_paths) != 9:
        raise ValueError(f"F{seed}: expected 9 scenario JSON files, found {len(scenario_paths)}")
    for scenario_path in scenario_paths:
        prepare_scenario(scenario_path, truth_path, image_root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="+", help="Fire seeds to prepare")
    parser.add_argument("--images", type=Path, help="Root of extracted crisisMMD image dataset")
    parser.add_argument("--outputs", type=Path, default=project_directory(project_root(__file__), "fire_seed_outputs"))
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds):
        parser.error("Fire seeds must be nonnegative")
    image_root = args.images or (project_directory(project_root(__file__), "crisisMMD"))
    for seed in dict.fromkeys(args.seeds):
        prepare_fire(seed, args.outputs, image_root)


if __name__ == "__main__":
    main()
