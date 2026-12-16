"""bootstrap paired H4 differences by resampling fires"""

import argparse
import csv
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

COMPARISONS = (
    ("direct_a1", "original_A2", "A2 minus A1"),
    ("direct_a1", "spatial_frozen_beta_075", "A3 minus A1"),
    ("original_A2", "spatial_frozen_beta_075", "A3 minus A2"),
    ("shortest_time", "spatial_frozen_beta_075", "A3 minus shortest time"),
    ("spatial_no_penalty", "spatial_frozen_beta_075", "A3 penalty on minus off"),
)


def read_routes(path):
    routes = defaultdict(dict)
    planners = {planner for baseline, candidate, _ in COMPARISONS
                for planner in (baseline, candidate)}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"planner", "fire", "scenario", "actual_h4_minutes", "feasible"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Input CSV is missing required route result columns.")
        for row in reader:
            planner = row["planner"]
            if planner not in planners:
                continue
            key = (row["fire"], row["scenario"])
            if key in routes[planner]:
                raise ValueError(f"Duplicate row for {planner}: {key}")
            if row["feasible"].lower() != "true":
                raise ValueError(f"No feasible route for {planner}: {key}")
            h4 = float(row["actual_h4_minutes"])
            if not math.isfinite(h4) or h4 < 0:
                raise ValueError(f"Invalid H4 minutes for {planner}: {key}")
            routes[planner][key] = h4
    return routes


def paired_fire_means(baseline, candidate):
    if not baseline or baseline.keys() != candidate.keys():
        raise ValueError("Both planners must have the same nonempty set of scenarios.")
    by_fire = defaultdict(list)
    for fire, scenario in sorted(baseline):
        key = (fire, scenario)
        by_fire[fire].append(candidate[key] - baseline[key])
    if len(by_fire) < 2 or any(len(differences) != 9 for differences in by_fire.values()):
        raise ValueError("Expected at least two fires with nine matched scenarios each.")
    return [mean(differences) for differences in by_fire.values()]


def percentile(sorted_values, probability):
    index = (len(sorted_values) - 1) * probability
    lower, upper = math.floor(index), math.ceil(index)
    return sorted_values[lower] + (index - lower) * (sorted_values[upper] - sorted_values[lower])


def summarize(routes, replicates, seed):
    for baseline, candidate, label in COMPARISONS:
        values = paired_fire_means(routes[baseline], routes[candidate])
        # reuse the same bootstrap draws when the fire sets match
        rng = random.Random(seed)
        bootstrap = sorted(mean(rng.choices(values, k=len(values))) for _ in range(replicates))
        yield {
            "comparison": label,
            "baseline": baseline,
            "candidate": candidate,
            "n_fires": len(values),
            "n_paired_scenarios": len(routes[baseline]),
            "mean_h4_difference_min": round(mean(values), 6),
            "ci_95_lower_min": round(percentile(bootstrap, 0.025), 6),
            "ci_95_upper_min": round(percentile(bootstrap, 0.975), 6),
            "fires_improved": sum(value < 0 for value in values),
            "fires_tied": sum(value == 0 for value in values),
            "fires_worsened": sum(value > 0 for value in values),
            "bootstrap_replicates": replicates,
            "seed": seed,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parents[2] / "results/final/heldout_routes.csv")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[2] / "results/final/heldout_paired_h4_bootstrap.csv")
    parser.add_argument("--replicates", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error("--replicates must be at least 2.")
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output path for the bootstrap results.")
    try:
        results = list(summarize(read_routes(args.input), args.replicates, args.seed))
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not compute the bootstrap results: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
