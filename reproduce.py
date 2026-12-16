"""Run the four offline analyses and check key report values."""
from pathlib import Path
import csv
import json
import math
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FINAL = ROOT / "results" / "final"

def check(label, actual, expected):
    if not math.isclose(actual, expected, abs_tol=1e-6):
        raise SystemExit(f"{label}: expected {expected}, got {actual}")

def main():
    if (ROOT / "results").exists():
        raise SystemExit("Move or rename the existing results directory before starting a clean run.")
    for folder in (ROOT / "fire_seed_outputs", ROOT / "data" / "fire_seed_outputs"):
        if folder.exists():
            raise SystemExit(f"Move {folder} outside this checkout so evaluation uses the archived inputs.")
    for script in ("eval_heldout", "ablation/evaluate_spatial_penalty_factorial",
                   "bootstrap_heldout_results", "diagnostics/retest_original_road_conformal_API"):
        subprocess.run([sys.executable, "-X", "utf8", "code/run.py", f"evaluation/{script}.py"],
                       cwd=ROOT, check=True)
    summary = json.loads((FINAL / "heldout_summary.json").read_text(encoding="utf-8"))
    for planner, h4 in {"direct_a1":6.418519, "original_A2":6.118519,
                        "spatial_frozen_beta_075":5.525926, "shortest_time":7.066667,
                        "spatial_no_penalty":6.329630}.items():
        record = summary["planners"][planner]
        check(planner, record["mean_actual_h4_minutes"], h4)
        check("scored", record["scored"], 270)
        check("infeasible", record["infeasible"], 0)
    coverage = summary["coverage"]["90"]
    check("correction", coverage["correction"], 14.023364)
    check("fires", coverage["covered_fires"], 28)
    check("routes", coverage["covered_scenarios"], 268)
    with (FINAL / "heldout_paired_h4_bootstrap.csv").open(encoding="utf-8",newline="") as stream:
        pair = next(r for r in csv.DictReader(stream) if r["comparison"]=="A3 minus A2")
    check("lower", float(pair["ci_95_lower_min"]), -1.855556)
    check("upper", float(pair["ci_95_upper_min"]), 0.714815)
    print("PASS: all five H4 means, feasibility, 90% coverage and A3-A2 interval match.")

if __name__ == "__main__":
    main()
