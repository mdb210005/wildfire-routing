from __future__ import annotations
import json
import math
from pathlib import Path

HAZARD_MAX = 4


def assessment_map(world_state, ground_truth):
    """Pair predicted and true hazards for every road.

    Use a predicted hazard of 0 when a road has no reported hazard.
    """
    observed = {}
    for r in world_state['roads']:
        edge = (r['start'], r['end'])
        if edge in observed:
            raise ValueError(f'Duplicate world-state road: {edge}')
        if r['hazard'] is not None and (type(r['hazard']) is not int or not 0 <= r['hazard'] <= 4):
            raise ValueError(f'Invalid predicted hazard: {edge}')
        observed[edge] = r['hazard'] if r['hazard'] is not None else 0
    truth_map = {}
    for r in ground_truth['ground_truth']:
        edge = (r['start'], r['end'])
        if edge in truth_map:
            raise ValueError(f'Duplicate ground-truth road: {edge}')
        if type(r['hazard']) is not int or not 0 <= r['hazard'] <= 4:
            raise ValueError(f'Invalid ground-truth hazard: {edge}')
        truth_map[edge] = r['hazard']
    if not set(observed).issubset(truth_map):
        raise ValueError(f'World-state roads not in ground truth: {set(observed)-set(truth_map)}')
    return [(observed.get(edge, 0), truth_hazard) for edge, truth_hazard in truth_map.items()]


def conformal_quantile(scores, coverage):
    """Finite-sample split-conformal quantile; returns 4 for infinite cutoff."""
    if not 0 < coverage < 1:
        raise ValueError('coverage must be between 0 and 1')
    if not scores:
        raise ValueError('No calibration scores supplied')
    if any(type(s) not in (int, float) or not math.isfinite(s) or s < 0 for s in scores):
        raise ValueError('Invalid calibration scores')
    n = len(scores)
    rank = math.ceil((n + 1) * coverage)
    if rank > n:
        return HAZARD_MAX, True
    return sorted(scores)[rank - 1], False

def observed_hazard_pairs(world_state, ground_truth):
    true_hazards = {
        (r["start"], r["end"]): r["hazard"]
        for r in ground_truth["ground_truth"]
    }

    pairs = []
    for road in world_state["roads"]:
        if road["hazard"] is None:
            continue

        edge = (road["start"], road["end"])
        pairs.append((road["hazard"], true_hazards[edge]))

    return pairs

def calibrate(cases, coverage=0.9, mode='scenario_max'):
    """Calibrate on observed road hazards, using the largest error per fire by default."""
    if mode not in ('scenario_max', 'road_pooled'):
        raise ValueError('mode must be scenario_max or road_pooled')
    grouped = {}
    n_roads = 0
    for fire_id, world_state, truth in cases:
        if not fire_id or truth.get('fire_id') != fire_id:
            raise ValueError('Fire ID missing or does not match ground truth')
        errors = [abs(pred - actual) for pred, actual in observed_hazard_pairs(world_state, truth)]
        if not errors:
            raise ValueError(f"No observed hazard predictions for fire {fire_id}")
        n_roads += len(errors)
        grouped.setdefault(fire_id, []).extend(errors)
    if not grouped:
        raise ValueError('No calibration examples')
    scores = ([max(errors) for errors in grouped.values()] if mode == 'scenario_max'
              else [e for errors in grouped.values() for e in errors])
    cutoff, vacuous = conformal_quantile(scores, coverage)
    return {
        'method': 'split_conformal_absolute_hazard_error',
        'mode': mode,
        'target_coverage': coverage,
        'quantile': cutoff,
        'vacuous_cutoff': vacuous,
        'calibration_fire_ids': sorted(grouped),
        'n_independent_fire_groups': len(grouped),
        'n_calibration_scores': len(scores),
        'n_road_observations': n_roads,
        'note': ('Scenario-max scores require exchangeable fire scenarios; grouping all variations of each fire avoids treating roads as independent.'
                 if mode == 'scenario_max' else
                 'Exploratory road-pooled calibration only: spatial and within-fire dependence can invalidate nominal coverage.'),
    }


def conformal_bounds(road_evidence, calibration):
    if calibration.get('method') != 'split_conformal_absolute_hazard_error':
        raise ValueError('Invalid or unknown calibration method')
    radius = calibration['quantile']
    if type(radius) not in (int, float) or not 0 <= radius <= 4:
        raise ValueError('Invalid calibrated hazard radius')
    bounds = {}
    for edge, road in road_evidence.items():
        if road['source'] == 'baseline':
            bounds[edge] = (0, HAZARD_MAX)
        else:
            point = road['hazard']
            bounds[edge] = (max(0, point - radius), min(HAZARD_MAX, point + radius))
    return bounds


def load_calibration(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def evaluate_coverage(world_state, ground_truth, calibration):
    radius = calibration['quantile']
    pairs = observed_hazard_pairs(world_state, ground_truth)
    if not pairs:
        raise ValueError("No observed hazard predictions to evaluate")
    covered = sum(abs(p-t) <= radius for p, t in pairs)
    return {'road_coverage': covered / len(pairs),
            'all_roads_covered': covered == len(pairs),
            'n_roads': len(pairs),
            'average_set_size': sum(min(4,p+radius)-max(0,p-radius)+1 for p,_ in pairs)/len(pairs)}
