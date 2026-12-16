"""rerun road-level conformal calibration using saved A2 responses"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from conformal_hazards_API import calibrate, observed_hazard_pairs

from spatial_inference import CONDITIONS, DENSITIES, Data
from wildfire_paths import find_input, project_directory, project_root


def save_json(path, obj):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def save_csv(path, rows):
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(120, 170)))
    p.add_argument("--output-prefix", type=Path, default=None)
    a = p.parse_args()

    if len(set(a.seeds)) != len(a.seeds):
        p.error("Duplicate fire seeds")
    root = project_root(__file__)
    saved = a.root or project_directory(root, "fire_seed_outputs")
    archive = None
    if a.root is None and not saved.is_dir():
        archive = find_input(root, "fire_seed_outputs.zip", "data")
    data = Data(root=saved, archive=archive)
    a.output_prefix = a.output_prefix or root / "results" / "final" / "original_road_retest"
    a.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    per_fire = []
    road_errors = []

    for seed in a.seeds:
        fire = f"F{seed}"
        truth = data.json(f"{fire}/{fire}_ground_truth.json")
        if truth.get("fire_id") != fire:
            raise ValueError(f"Ground truth fire ID mismatch: {fire}")
        errors = []
        for condition in CONDITIONS:
            for density in DENSITIES:
                scenario = f"{fire}_{condition}_{density}"
                response = data.json(f"{fire}/{scenario}/A2_prompt_and_evidence/A2_response.json")
                pairs = observed_hazard_pairs(response, truth)
                if not pairs:
                    raise ValueError(f"No observed-road predictions in {scenario}")
                errors.extend(abs(pred - actual) for pred, actual in pairs)
                road_errors.extend(abs(pred - actual) for pred, actual in pairs)
                cases.append((fire, response, truth))
        per_fire.append({"fire": fire, "max_abs_observed_road_error": max(errors),
                         "observed_road_predictions": len(errors),
                         "severe_error_count": sum(e >= 3 for e in errors)})

    if data.zip:
        data.zip.close()

    # for each fire use largest road error across all evidence packets
    result = calibrate(cases, coverage=0.90, mode="scenario_max")
    result["fire_max_errors"] = {x["fire"]: x["max_abs_observed_road_error"] for x in per_fire}
    result["error_histogram"] = dict(sorted(Counter(x["max_abs_observed_road_error"] for x in per_fire).items()))
    q = result["quantile"]
    result["observed_bound_saturation_fraction"] = sum(
        min(4, pred + q) == 4 for fire, response, truth in cases
        for pred, actual in observed_hazard_pairs(response, truth)
    ) / len(road_errors)

    out_json = a.output_prefix.with_name(a.output_prefix.name + "_calibration.json")
    out_csv = a.output_prefix.with_name(a.output_prefix.name + "_fire_errors.csv")
    save_json(out_json, result)
    save_csv(out_csv, per_fire)

    print(f"Fires: {len(per_fire)}; evidence scenarios: {len(cases)}; observed-road predictions: {len(road_errors)}")
    print("Max absolute error per fire:", result["error_histogram"])
    print(f"Original road-level 90% conformal radius: q={q}")
    print(f"Fraction of observed roads whose upper bound saturates at 4: {result['observed_bound_saturation_fraction']:.1%}")
    print(f"Files: {out_json}, {out_csv}")


if __name__ == "__main__":
    main()
