"""run the fire notebook and build evidence packets for one or more seeds"""

import argparse
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from wildfire_paths import find_input, project_directory, project_root
from generate_information_packets_API import PACKET_SIZES, generate


def run_seed(seed: int, notebook_path: Path, work_dir: Path) -> Path:
    fire_dir = project_directory(work_dir, "fire_seed_outputs") / f"F{seed}"
    truth_path = fire_dir / f"F{seed}_ground_truth.json"
    history_path = fire_dir / "private_world.json"

    if truth_path.exists() and history_path.exists():
        print(f"F{seed}: ground truth and history already exist; skipping.", flush=True)
        return truth_path
    if fire_dir.exists() and any(fire_dir.iterdir()):
        raise FileExistsError(f"F{seed}: incomplete fire output in {fire_dir}")

    print(f"F{seed}: running fire simulation...", flush=True)
    notebook = nbformat.read(notebook_path, as_version=4)
    old_seed = os.environ.get("FIRE_SEED")
    old_output = os.environ.get("WILDFIRE_FIRE_OUTPUTS")
    os.environ["WILDFIRE_FIRE_OUTPUTS"] = str(fire_dir.parent)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.source = cell.source.replace('Path("fire_seed_outputs")', 'Path(os.environ.get("WILDFIRE_FIRE_OUTPUTS", "fire_seed_outputs"))')
    os.environ["FIRE_SEED"] = str(seed)
    try:
        client = NotebookClient(
            notebook,
            timeout=600,
            kernel_name="python3",
            resources={"metadata": {"path": str(work_dir)}},
        )
        client.execute()
    finally:
        if old_output is None:
            os.environ.pop("WILDFIRE_FIRE_OUTPUTS", None)
        else:
            os.environ["WILDFIRE_FIRE_OUTPUTS"] = old_output
        if old_seed is None:
            os.environ.pop("FIRE_SEED", None)
        else:
            os.environ["FIRE_SEED"] = old_seed

    if not truth_path.is_file() or not history_path.is_file():
        raise RuntimeError(f"F{seed}: notebook finished but expected output files are missing")
    print(f"F{seed}: saved to {fire_dir}", flush=True)
    return truth_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", type=int, nargs="+", help="fire seed numbers")
    args = parser.parse_args()

    work_dir = project_root(__file__)
    notebook_path = find_input(work_dir, "fire_seed_API.ipynb", "code")
    if any(seed < 0 for seed in args.seeds):
        parser.error("Fire seeds must be nonnegative integers")

    for seed in dict.fromkeys(args.seeds):
        truth_path = run_seed(seed, notebook_path, work_dir)
        fire_dir = truth_path.parent
        expected = [
            fire_dir / f"F{seed}_{evidence_type}_{density}" / f"F{seed}_{density}_scenario.json"
            for evidence_type in ("fresh", "stale", "conflicting")
            for density, _ in PACKET_SIZES
        ]
        existing = [p for p in expected if p.exists()]
        if len(existing) == len(expected):
            print(f"F{seed}: all nine evidence packets already exist; skipping.", flush=True)
            continue
        if existing:
            raise FileExistsError(f"F{seed}: found {len(existing)} of {len(expected)} packets in {fire_dir}")
        print(f"F{seed}: generating nine evidence packets...", flush=True)
        created = generate(truth_path)
        if len(created) != len(expected) or not all(p.is_file() for p in expected):
            raise RuntimeError(f"F{seed}: evidence generation did not produce all nine packets")
        print(f"F{seed}: created nine evidence packets.", flush=True)


if __name__ == "__main__":
    main()
