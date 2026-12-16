"""build sparse, medium, and dense evidence packets (4, 6, and 8 roads)"""
from __future__ import annotations
import argparse
import json
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from wildfire_paths import find_input, project_root
import csv

HAZARD_REPORTS = {
    0: "The road is passable, with no visible fire or smoke nearby.",
    1: "The road is passable. Smoke is visible nearby but is not affecting the road.",
    2: "The road is passable. Smoke affects the road, but visibility remains adequate.",
    3: "The road is passable, but fire is close to the road corridor.",
    4: "Flames directly affect the road corridor. Passage has not been reported blocked.",
}
PACKET_SIZES = (("sparse", 4), ("medium", 6), ("dense", 8))

def load_image_catalog(csv_path: Path) -> dict:
    catalog = {level: [] for level in range(5)}

    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row["label"] in ("0", "1", "2", "3", "4"):
                catalog[int(row["label"])].append(row)

    return catalog

def roads_at_minute(world: dict, minute: int) -> list[dict]:
    step_minutes = world["step_minutes"]

    if minute < 0 or minute % step_minutes != 0:
        raise ValueError("Observation minute must align with a simulation step")

    step = minute // step_minutes
    history = world["road_truth_history"]

    if step >= len(history):
        raise ValueError("Observation minute exceeds the fire history")

    return history[step]

def contradictory_hazard(hazard: int, rng: random.Random) -> int:
    candidates = [
        level for level in range(5)
        if abs(level - hazard) >= 2
    ]
    return rng.choice(candidates)

def select_images(roads, catalog, seed):
    rng = random.Random(seed + 1000)
    assignments = {}
    used_images = set()

    # at least one image for each evidence packet
    image_count = 1 + (rng.random() < 0.5)

    first_road = rng.choice(roads[:4])
    image_roads = [first_road]

    if image_count == 2:
        remaining = [r for r in roads if r is not first_road]
        image_roads.append(rng.choice(remaining))

    for road in image_roads:
        candidates = [
            img for img in catalog[road["hazard"]]
            if img["image_id"] not in used_images
        ]

        if not candidates:
            raise ValueError(f"No images available for hazard {road['hazard']}")

        image = rng.choice(candidates)
        used_images.add(image["image_id"])

        edge = (road["start"], road["end"])
        assignments[edge] = Path(image["image_path"]).name

    return assignments

def choose_roads(ground_truth: dict, seed: int) -> list[dict]:
    roads = list(ground_truth["ground_truth"])
    if len(roads) < 8:
        raise ValueError("At least 8 road records are needed for dense evidence")
    network = {(r["start"],r["end"]) for r in ground_truth["network"]}
    if len(network) != len(roads) or set((r["start"],r["end"]) for r in roads) != network:
        raise ValueError("Network and ground-truth edges must match exactly")
    if len(network) != len(set(network)):
        raise ValueError("Duplicate directed roads")
    for road in roads:
        if road["hazard"] not in HAZARD_REPORTS:
            raise ValueError("Hazards must be integers 0–4")
        if road["status"] not in ("open", "blocked"):
            raise ValueError("Unsupported ground-truth status")
    rng = random.Random(seed)
    # pick roads with distinct hazard levels 
    by_level = defaultdict(list)
    for road in roads:
        by_level[road["hazard"]].append(road)
    for pool in by_level.values():
        rng.shuffle(pool)
    categories = list(by_level)
    rng.shuffle(categories)
    selected = [by_level[level].pop() for level in categories[:4]]
    remaining = [r for r in roads if (r["start"], r["end"]) not in
                 {(v["start"],v["end"]) for v in selected}]
    rng.shuffle(remaining)
    selected.extend(remaining[:8-len(selected)])
    return selected

def build_packet(truth: dict, selected: list[dict], condition: str,
                 image_assignments: dict, current_time: str,
                 observation_time: str, evidence_type: str = "fresh",
                 conflicts: dict | None = None) -> dict:
    fire_id = truth["fire_id"]
    scenario_id = f"{fire_id}_{evidence_type}_{condition}"
    conflicts = conflicts or {}
    rows = [f"Scenario: {scenario_id}",f"Current time: {current_time}",
            "All times refer to the same day and time zone.","", "Location directory:"]
    for r in selected:
        u,v = r["start"],r["end"]
        rows.append(f"- Road {u} to {v}: {u} → {v}")
    rows.extend(["", "Evidence:", ""])
    for i,r in enumerate(selected,1):
        u,v = r["start"],r["end"]
        edge = (u, v)
        if edge in image_assignments:
            report = "See attached photograph for road conditions at the observation time."
        elif r["status"] == "blocked":
            report = "The road is blocked and cannot be traversed."
        else:
            report = HAZARD_REPORTS[r["hazard"]]
        rows.extend([f"E{i}",f"Location: Road {u} to {v}",
                    f"Observation time: {observation_time}",
                    f"{'Source A report' if edge in conflicts else 'Report'}: {report}"])
        if edge in image_assignments and r["status"] == "blocked":
            rows.append("Road status: Blocked. Travel is prohibited.")
        if edge in image_assignments:
            image_name = image_assignments[edge]
            rows.append(f"Attached image of conditions along Road {u} to {v}: {image_name}")

        if edge in conflicts:
            rows.append(f"Source B observation time: {observation_time}")
            rows.append(f"Source B report: {HAZARD_REPORTS[conflicts[edge]]}")

        rows.append("")
    rows.extend(["No observations are supplied for other roads.",
                 "Reports are constructed category cues assigned to simulated road segments; ",
                 "they are not predictions of real smoke physics. Reports concern only their specified direction."])
    if any((r["start"], r["end"]) in image_assignments for r in selected):
        rows.append(
            "Images are real wildfire photographs assigned to simulated road "
            "locations and observation times for this experiment."
        )
    return {"scenario_id":scenario_id,"fire_id":fire_id,"condition":condition,
            "current_time":current_time,
            "image_filenames":[
                image_assignments[(r["start"], r["end"])]
                for r in selected
                if (r["start"], r["end"]) in image_assignments
            ],
            "evidence_text":"\n".join(rows).strip()+"\n"}

def generate(truth_path: Path, output_dir: Path | None = None):
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    world_path = truth_path.parent / truth["full_history_file"]
    if not world_path.exists():
        world_path = truth_path.parent.parent / truth["full_history_file"]

    if not world_path.exists():
        raise FileNotFoundError(f"Fire history not found: {world_path}")

    world = json.loads(world_path.read_text(encoding="utf-8-sig"))

    if world["fire_seed"] != truth["simulation_settings"]["fire_seed"]:
        raise ValueError("Fire history and ground truth have different seeds")
    fire_id = truth["fire_id"]
    seed = int(truth.get("simulation_settings",{}).get("fire_seed",0))
    picked = choose_roads(truth, seed)
    snap = int(truth["snapshot_minute"])
    lag = int(truth["simulation_settings"]["observation_lag_steps"]) * world["step_minutes"]

    fresh_roads = roads_at_minute(world, snap - lag)
    fresh_lookup = {(r["start"], r["end"]): r for r in fresh_roads}

    fresh_picked = [
        fresh_lookup[(r["start"], r["end"])]
        for r in picked
    ]
    rng = random.Random(seed + 2000)

    stale_minute = rng.choice(
        list(range(18, 25, world["step_minutes"]))
    )

    stale_roads = roads_at_minute(world, stale_minute)
    stale_lookup = {(r["start"], r["end"]): r for r in stale_roads}

    stale_picked = [
        stale_lookup[(r["start"], r["end"])]
        for r in picked
    ]
    catalog_path = find_input(project_root(__file__), "wildfire_hazard_labels_corrected.csv", "data")
    image_catalog = load_image_catalog(catalog_path)
    image_assignments = select_images(fresh_picked, image_catalog, seed)
    stale_image_assignments = select_images(stale_picked, image_catalog, seed + 3000)
    conflict_rng = random.Random(seed + 4000)

    first_conflict = conflict_rng.choice(fresh_picked[:4])
    second_conflict = conflict_rng.choice(fresh_picked[4:6])

    conflict_roads = {
        (r["start"], r["end"])
        for r in (first_conflict, second_conflict)
    }
    conflicts = {
        edge: contradictory_hazard(
            next(
                r["hazard"] for r in fresh_picked
                if (r["start"], r["end"]) == edge
            ),
            conflict_rng
        )
        for edge in conflict_roads
    }
    reference = datetime(2000,1,1,12,0)
    current_time = (reference+timedelta(minutes=snap)).strftime("%H:%M")
    observation_time = (reference+timedelta(minutes=snap-lag)).strftime("%H:%M")
    stale_observation_time = (
        reference + timedelta(minutes=stale_minute)
    ).strftime("%H:%M")
    if output_dir is None:
        parent = truth_path.parent
        normalized = parent.name.lower().replace(" ","").replace("_","").replace("-","")
        fire_dir = parent.parent if normalized == "groundtruth" else parent
        if fire_dir.name.lower() != fire_id.lower():
            raise ValueError("Ground-truth JSON must be inside a fire folder (Fxx) or its Ground Truth subfolder; use --output otherwise")
        output_dir = fire_dir
    paths = []

    evidence_sets = [
        ("fresh", fresh_picked, image_assignments, observation_time),
        ("stale", stale_picked, stale_image_assignments, stale_observation_time),
        ("conflicting", fresh_picked, image_assignments, observation_time),
    ]

    for evidence_type, roads, images, obs_time in evidence_sets:
        for condition, size in PACKET_SIZES:
            packet = build_packet(
                truth, roads[:size], condition, images,
                current_time, obs_time,
                evidence_type=evidence_type,
                conflicts=conflicts if evidence_type == "conflicting" else None
            )

            folder = output_dir / f"{fire_id}_{evidence_type}_{condition}"
            folder.mkdir(parents=True, exist_ok=True)

            path = folder / f"{fire_id}_{condition}_scenario.json"

            if path.exists():
                raise FileExistsError(
                    f"Refusing to overwrite existing scenario: {path}"
                )

            path.write_text(json.dumps(packet, indent=2), encoding="utf-8")
            paths.append(path)

    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth",nargs="?",type=Path)
    parser.add_argument("--output",type=Path,help="Output fire folder, when not using standard Fxx layout")
    args=parser.parse_args()
    if args.ground_truth is None:
        from tkinter import Tk, filedialog
        root=Tk();root.withdraw();root.attributes('-topmost',True)
        selected=filedialog.askopenfilename(title="Select fire ground-truth JSON",filetypes=[("JSON","*.json")]);root.destroy()
        if not selected: return
        args.ground_truth=Path(selected)
    for p in generate(args.ground_truth, args.output):
        print("Created:", p)

if __name__=="__main__":main()
