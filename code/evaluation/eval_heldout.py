"""score held-out routes and check A3 coverage using saved responses"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import networkx as nx

from controlled_architectures_API import plan_arch_2
from spatial_inference import CONDITIONS, DENSITIES, Data, load_coordinates, predict
from wildfire_paths import find_input, project_directory, project_root


A1 = "direct_a1"
A2 = "original_A2"
A3 = "spatial_frozen_beta_075"
METHOD = "selected_route_spatial_beta075_max9_signed_exposure_residual"
TARGETS = ("70", "80", "90", "95")
PACKET_SIZES = {"sparse": 4, "medium": 6, "dense": 8}
BETA = 0.75
RADIUS_M = 1600.0
AGE_HALF_LIFE_MIN = 30.0
METRICS = ("actual_h4_minutes", "actual_exposure", "travel_time")
ROUTE_COLUMNS = (
    "fire", "scenario", "condition", "density", "planner", "route", "feasible",
    "travel_time", "actual_exposure", "actual_h4_minutes", "actual_max_hazard",
    "blocked_edges_used", "a1_response_status", "unsupported_minutes",
    "predicted_exposure", "signed_underestimation",
    *(f"{name}_{target}" for target in TARGETS for name in ("upper", "covered", "nontrivial")),
)


def score_route(route, graph, truth):
    edges = list(zip(route, route[1:]))
    times = [graph.edges[edge]["travel_time"] for edge in edges]
    hazards = [truth[edge]["hazard"] for edge in edges]
    blocked = [edge for edge in edges if truth[edge]["status"] == "blocked"]
    return dict(
        route=json.dumps(route), feasible=not blocked, travel_time=sum(times),
        actual_exposure=sum(t * h / 4 for t, h in zip(times, hazards)),
        actual_h4_minutes=sum(t for t, h in zip(times, hazards) if h == 4),
        actual_max_hazard=max(hazards), blocked_edges_used=json.dumps(blocked),
    )


def score_a1(data, folder, graph, truth, start, end):
    try:
        response = data.json(f"{folder}/A1_response.json")
    except (FileNotFoundError, KeyError):
        invalid = f"{folder}/A1_invalid_response.txt"
        if data.zip:
            recorded = data.prefix + invalid in data.names
        else:
            recorded = (data.root / invalid).is_file()
        return ({"feasible": False}, "invalid_response") if recorded else ({}, "pending")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {"feasible": False}, "invalid_response"

    if not isinstance(response, dict) or "route" not in response:
        return {"feasible": False}, "invalid_response"
    route = response["route"]
    invalid_score = {"route": json.dumps(route), "feasible": False}
    if route is None:
        return invalid_score, "no_route"
    if (
        not isinstance(route, list) or len(route) < 2
        or any(type(node) is not int for node in route)
        or route[0] != start or route[-1] != end or len(set(route)) != len(route)
        or any(not graph.has_edge(u, v) for u, v in zip(route, route[1:]))
    ):
        return invalid_score, "invalid_route"
    scores = score_route(route, graph, truth)
    return scores, "feasible" if scores["feasible"] else "blocked_route"


def evaluate(
    data, coordinates, seeds, quantiles, include_a1, *,
    calibration_only=False, road_rows=None,
):
    for seed in seeds:
        fire = f"F{seed}"
        ground = data.json(f"{fire}/{fire}_ground_truth.json")
        graph = nx.DiGraph()
        for road in ground["network"]:
            graph.add_edge(road["start"], road["end"], travel_time=float(road["travel_time"]))
        truth = {(road["start"], road["end"]): road for road in ground["ground_truth"]}
        if set(graph.edges) != set(truth):
            raise ValueError(f"Inconsistent network and ground truth for {fire}")
        midpoints = {
            (u, v): tuple((a + b) / 2 for a, b in zip(coordinates[u], coordinates[v]))
            for u, v in graph.edges
        }
        start, end = ground["start_node"], ground["exit_node"]

        for condition in CONDITIONS:
            for density in DENSITIES:
                scenario = f"{fire}_{condition}_{density}"
                folder = f"{fire}/{scenario}"
                case = dict(fire=fire, scenario=scenario, condition=condition, density=density)
                response = data.json(f"{folder}/A2_prompt_and_evidence/A2_response.json")
                reports = {(road["start"], road["end"]): road for road in response["roads"]}
                if (len(reports) != PACKET_SIZES[density] or len(reports) != len(response["roads"])
                        or not reports.keys() <= set(graph.edges)):
                    raise ValueError(f"Invalid A2 road observations for {scenario}")

                if road_rows is not None:
                    for edge, report in reports.items():
                        road_rows.append(dict(
                            case,
                            road_start=edge[0],
                            road_end=edge[1],
                            reported_hazard=report["hazard"],
                            ground_truth_hazard=truth[edge]["hazard"],
                            reported_confidence=report["confidence"],
                        ))

                if not calibration_only:
                    a2_route, _, _, _ = plan_arch_2(graph, None, response, start, end)
                    if a2_route is None:
                        a2_scores = {"route": "null", "feasible": False}
                    else:
                        a2_scores = score_route(a2_route, graph, truth)
                    yield dict(case, planner=A2, **a2_scores)

                inferred = predict(graph.edges, reports, midpoints, RADIUS_M, AGE_HALF_LIFE_MIN)
                unsupported = {
                    edge: edge not in reports and inferred[edge][2] <= 1e-9 for edge in graph.edges
                }
                allowed = graph.copy()
                allowed.remove_edges_from(
                    edge for edge, report in reports.items() if report["status"] == "blocked"
                )

                def spatial_weight(beta):
                    def weight(u, v, road):
                        edge = (u, v)
                        return road["travel_time"] * (
                            inferred[edge][0] / 4 + 1.0 + beta * int(unsupported[edge])
                        )
                    return weight

                try:
                    routes = {
                        A3: nx.shortest_path(allowed, start, end, weight=spatial_weight(BETA))
                    }
                    if not calibration_only:
                        routes["shortest_time"] = nx.shortest_path(
                            allowed, start, end, weight="travel_time"
                        )
                        routes["spatial_no_penalty"] = nx.shortest_path(
                            allowed, start, end, weight=spatial_weight(0)
                        )
                except nx.NetworkXNoPath as error:
                    raise ValueError(f"No route under the observed road constraints for {scenario}") from error

                for planner, route in routes.items():
                    scores = score_route(route, graph, truth)
                    if planner == A3:
                        edges = list(zip(route, route[1:]))
                        predicted = sum(graph.edges[e]["travel_time"] * inferred[e][0] / 4 for e in edges)
                        scores.update(
                            predicted_exposure=predicted,
                            unsupported_minutes=sum(
                                graph.edges[e]["travel_time"] for e in edges if unsupported[e]
                            ),
                            signed_underestimation=scores["actual_exposure"] - predicted,
                        )
                        for target, correction in quantiles.items():
                            upper = predicted + correction
                            scores[f"upper_{target}"] = upper
                            scores[f"covered_{target}"] = int(scores["actual_exposure"] <= upper + 1e-9)
                            scores[f"nontrivial_{target}"] = int(upper < scores["travel_time"] - 1e-9)
                    yield dict(case, planner=planner, **scores)

                if include_a1:
                    scores, status = score_a1(
                        data, f"{folder}/A1_prompt_and_evidence", graph, truth, start, end
                    )
                    yield dict(case, planner=A1, a1_response_status=status, **scores)


def summarize(rows, quantiles):
    by_planner = defaultdict(list)
    spatial_by_fire = defaultdict(list)
    pairs = defaultdict(dict)
    for row in rows:
        planner = row["planner"]
        by_planner[planner].append(row)
        if planner == A3:
            spatial_by_fire[row["fire"]].append(row)
        if planner in (A2, A3):
            pairs[row["scenario"]][planner] = row

    planners = {}
    for planner, routes in by_planner.items():
        scored = [row for row in routes if "travel_time" in row]
        planners[planner] = dict(
            scenarios=len(routes), scored=len(scored),
            infeasible=sum(row.get("feasible") is False for row in routes),
            **{f"mean_{key}": mean(row[key] for row in scored) if scored else None for key in METRICS},
        )

    matched = [p for p in pairs.values() if all("travel_time" in p[name] for name in (A2, A3))]
    comparison = dict(
        matched_scenarios=len(matched),
        changed_routes=sum(p[A2]["route"] != p[A3]["route"] for p in matched),
        **{f"mean_delta_{key}": mean(p[A3][key] - p[A2][key] for p in matched)
           if matched else None for key in METRICS},
    )
    coverage = {}
    for target, correction in quantiles.items():
        covered = f"covered_{target}"
        coverage[target] = dict(
            correction=correction, fires=len(spatial_by_fire),
            covered_fires=sum(all(row[covered] for row in routes) for routes in spatial_by_fire.values()),
            scenarios=len(by_planner[A3]),
            covered_scenarios=sum(row[covered] for row in by_planner[A3]),
            mean_upper_bound=mean(row[f"upper_{target}"] for row in by_planner[A3]),
            nontrivial_bounds=sum(row[f"nontrivial_{target}"] for row in by_planner[A3]),
        )
    return dict(planners=planners, a3_minus_a2=comparison, coverage=coverage,
                a1_response_status=dict(Counter(row["a1_response_status"] for row in by_planner[A1])))


def load_or_fit_calibration(root, explicit_path, data, coordinates):
    calibration_seeds = range(120, 170)
    expected = {f"F{seed}" for seed in calibration_seeds}
    if explicit_path:
        return json.loads(explicit_path.read_text(encoding="utf-8-sig"))
    matches = []
    for folder in (root / "data", root):
        for path in sorted(folder.glob("*calibration*.json")):
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            if payload.get("method") == METHOD and set(payload.get("fires", ())) == expected:
                matches.append((path, payload))
    if matches:
        path, payload = matches[0]
        if any(other["quantiles"] != payload["quantiles"] for _, other in matches[1:]):
            raise ValueError("Conflicting frozen calibration files. Select one with --calibration-json.")
        print(f"Using frozen calibration: {path.name}")
        return payload

    print("Building selected-route calibration from F120–F169.", flush=True)
    residuals = defaultdict(list)
    for row in evaluate(data, coordinates, calibration_seeds, {}, False, calibration_only=True):
        residuals[row["fire"]].append(row["signed_underestimation"])
    maximum_by_fire = {fire: max(values) for fire, values in residuals.items()}
    scores = sorted(maximum_by_fire.values())
    quantiles = {
        target: scores[math.ceil((len(scores) + 1) * int(target) / 100 - 1e-12) - 1]
        for target in TARGETS
    }
    return dict(method=METHOD, fires=sorted(maximum_by_fire),
                quantiles=quantiles, fire_max_signed_errors=maximum_by_fire)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--root", type=Path, help="Path to the fire_seed_outputs directory")
    source.add_argument("--archive", type=Path, help="ZIP of fire_seed_outputs")
    parser.add_argument("--calibration-json", type=Path)
    parser.add_argument("--notebook", type=Path, help="Notebook containing the network coordinates")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(170, 200)))
    parser.add_argument("--skip-a1", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")

    root = project_root(__file__)
    input_root = args.root or (None if args.archive else project_directory(root, "fire_seed_outputs"))
    if input_root is not None and not input_root.is_dir() and args.root is None:
        args.archive = find_input(root, "fire_seed_outputs.zip", "data", required=False)
        if args.archive is None:
            parser.error("Put fire_seed_outputs or fire_seed_outputs.zip at the repo root or in data/.")
        input_root = None
    notebook = args.notebook or find_input(root, "fire_seed_API.ipynb", "code")
    output_dir = args.output_dir or root / "results" / "final"
    routes_path = output_dir / "heldout_routes.csv"
    roads_path = output_dir / "heldout_road_hazard_data.csv"
    summary_path = output_dir / "heldout_summary.json"
    calibration_path = output_dir / "heldout_calibration_used.json"
    for path in (routes_path, roads_path, summary_path, calibration_path):
        if path.exists():
            parser.error(f"Output already exists: {path}. Choose a new --output-dir.")

    data = Data(root=input_root, archive=args.archive)
    try:
        coordinates = load_coordinates(notebook)
        calibration = load_or_fit_calibration(root, args.calibration_json, data, coordinates)
        if calibration.get("method") != METHOD:
            parser.error("Expected frozen selected-route calibration.")
        if set(calibration["fires"]) & {f"F{seed}" for seed in args.seeds}:
            parser.error("Calibration and evaluation fires overlap.")
        quantiles = {target: float(calibration["quantiles"][target]) for target in TARGETS}
        road_rows = []
        rows = list(evaluate(
            data, coordinates, args.seeds, quantiles, not args.skip_a1,
            road_rows=road_rows,
        ))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Evaluation could not finish: {error}\n")
    finally:
        if data.zip:
            data.zip.close()
    summary = summarize(rows, quantiles)

    output_dir.mkdir(parents=True, exist_ok=True)
    with routes_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ROUTE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with roads_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(road_rows[0]))
        writer.writeheader()
        writer.writerows(road_rows)
    with summary_path.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    with calibration_path.open("x", encoding="utf-8") as stream:
        json.dump(calibration, stream, indent=2)
        stream.write("\n")

    for planner, result in summary["planners"].items():
        h4 = result["mean_actual_h4_minutes"]
        value = f"{h4:.3f} min" if h4 is not None else "unavailable"
        print(f"{planner}: mean H4 {value} ({result['scored']}/{result['scenarios']} scored)")
    delta = summary["a3_minus_a2"]["mean_delta_travel_time"]
    if delta is not None:
        print(f"A3 minus A2 mean travel time on matched scenarios: {delta:+.3f} min")
    coverage = summary["coverage"]["90"]
    print(f"90% target, simultaneous fire coverage: {coverage['covered_fires']}/{coverage['fires']}")
    print(f"Saved {routes_path} and {summary_path}")


if __name__ == "__main__":
    main()
