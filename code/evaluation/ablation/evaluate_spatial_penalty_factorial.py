"""compare nominal and spatial hazards with the penalty on and off - all four runs use the same set of unsupported roads"""

import argparse,csv,json,statistics
from collections import Counter, defaultdict
from pathlib import Path
import networkx as nx
from spatial_inference import CONDITIONS, DENSITIES, Data, load_coordinates, predict
from wildfire_paths import find_input, project_directory, project_root

FROZEN_BETA=0.75
FROZEN_TIME_WEIGHT=1.0
FROZEN_RADIUS_M=1600.0
FROZEN_AGE_HALF_LIFE_MIN=30.0

def metric(route,g,truth):
    ed=list(zip(route,route[1:]))
    return dict(route=json.dumps(route),travel_time=sum(g.edges[e]['travel_time'] for e in ed),
                actual_exposure=sum(g.edges[e]['travel_time']*truth[e]['hazard']/4 for e in ed),
                actual_h4_minutes=sum(g.edges[e]['travel_time'] for e in ed if truth[e]['hazard']==4),
                feasible=all(truth[e]['status']!='blocked' for e in ed))

def run(args):
    data=Data(root=args.root,archive=args.archive)
    coords=load_coordinates(args.notebook)
    results=[]
    arm_specs = (
        ('nominal_no_penalty', False, 0.0),
        ('nominal_with_penalty', False, FROZEN_BETA),
        ('spatial_no_penalty', True, 0.0),
        ('spatial_frozen_beta_075', True, FROZEN_BETA),
    )
    for seed in args.seeds:
        fid=f'F{seed}'
        ground=data.json(f'{fid}/{fid}_ground_truth.json')
        truth={(e['start'],e['end']):e for e in ground['ground_truth']}
        g=nx.DiGraph()
        for e in ground['network']:
            g.add_edge(e['start'],e['end'],travel_time=float(e['travel_time']))
        if set(g.edges())!=set(truth): raise ValueError(f'{fid}: inconsistent ground-truth edges')
        mid={e:tuple((coords[e[0]][k]+coords[e[1]][k])/2 for k in range(2)) for e in g.edges()}
        for condition in CONDITIONS:
            for density in DENSITIES:
                sid=f'{fid}_{condition}_{density}'
                response=data.json(f'{fid}/{sid}/A2_prompt_and_evidence/A2_response.json')
                reports={(r['start'],r['end']):r for r in response['roads']}
                if len(reports)!=len(response['roads']) or not set(reports)<=set(g.edges()):
                    raise ValueError(f'Invalid road observations: {sid}')
                inferred=predict(g.edges(),reports,mid,FROZEN_RADIUS_M,FROZEN_AGE_HALF_LIFE_MIN)
                spatial={e:item[0] for e,item in inferred.items()}
                nominal={e:item[1] for e,item in inferred.items()}
                unsupported={e:(e not in reports and inferred[e][2]<=1e-9) for e in g.edges()}
                usable=g.copy()
                usable.remove_edges_from(e for e,r in reports.items() if r['status']=='blocked')
                if not nx.has_path(usable,ground['start_node'],ground['exit_node']):
                    raise ValueError(f'No route after removing roads reported blocked: {sid}')
                shortest=nx.shortest_path(usable,ground['start_node'],ground['exit_node'],weight='travel_time')
                for label, use_spatial, beta in arm_specs:
                    hazards = spatial if use_spatial else nominal
                    route = nx.shortest_path(
                        usable, ground['start_node'], ground['exit_node'],
                        weight=lambda u, v, d: float(d['travel_time']) * (
                            hazards[(u, v)] / 4 + FROZEN_TIME_WEIGHT
                            + beta * int(unsupported[(u, v)])
                        ),
                    )
                    ed = list(zip(route, route[1:]))
                    results.append(dict(
                        fire=fid, scenario=sid, condition=condition, density=density,
                        planner=label, beta=beta, changed_vs_shortest=int(route != shortest),
                        predicted_exposure=sum(g.edges[e]['travel_time'] * hazards[e] / 4 for e in ed),
                        **metric(route, g, truth),
                    ))
        print('Processed',fid,flush=True)
    if args.output.exists():raise FileExistsError(f'Refusing to overwrite {args.output}')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as fh:
        w=csv.DictWriter(fh,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    by=defaultdict(list)
    for r in results:by[r['planner']].append(r)
    print('\nPlanner | n scenarios | avg actual H4 min | avg actual exposure | avg time | deviations vs shortest | infeasible')
    for label,rr in by.items():
        print(f'{label} | {len(rr)} | {statistics.mean(r["actual_h4_minutes"] for r in rr):.3f} | '
              f'{statistics.mean(r["actual_exposure"] for r in rr):.3f} | '
              f'{statistics.mean(r["travel_time"] for r in rr):.3f} | '
              f'{sum(r["changed_vs_shortest"] for r in rr)} | {sum(not r["feasible"] for r in rr)}')
    scenarios = defaultdict(dict)
    groups = defaultdict(list)
    for r in results:
        scenarios[(r['fire'], r['condition'], r['density'])][r['planner']] = r
    route_changes = defaultdict(Counter)
    for (_, condition, density), arms in scenarios.items():
        baseline = arms["spatial_no_penalty"]
        penalized = arms["spatial_frozen_beta_075"]
        if baseline["route"] == penalized["route"]:
            result = "unchanged_route"
        else:
            difference = penalized["actual_h4_minutes"] - baseline["actual_h4_minutes"]
            result = ("lower_h4" if difference < -1e-9
                      else "higher_h4" if difference > 1e-9 else "equal_h4")
        route_changes[density][result] += 1
        groups[(condition, density)].append(arms)

    print('\nCondition | Density | Nominal beta=0 | Nominal beta=.75 | Spatial beta=0 | Spatial beta=.75 | Penalty nominal | Penalty spatial | Interaction (H4 min)')
    for condition in CONDITIONS:
        for density in DENSITIES:
            group = groups[(condition, density)]
            means = [statistics.mean(arms[label]['actual_h4_minutes'] for arms in group)
                     for label, _, _ in arm_specs]
            nominal_effect = means[1] - means[0]
            spatial_effect = means[3] - means[2]
            values = ' | '.join(f'{mean:.3f}' for mean in means)
            print(f'{condition} | {density} | {values} | {nominal_effect:+.3f}'
                  f' | {spatial_effect:+.3f} | {spatial_effect-nominal_effect:+.3f}')
    print("\nSpatial penalty route changes by density")
    for density in DENSITIES:
        print(density, dict(route_changes[density]))
    print('Saved',args.output)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    src=p.add_mutually_exclusive_group()
    src.add_argument('--root',type=Path)
    src.add_argument('--archive',type=Path)
    p.add_argument('--seeds',type=int,nargs='+',default=list(range(170,200)))
    p.add_argument('--development-check',action='store_true')
    p.add_argument('--notebook',type=Path,default=None)
    p.add_argument('--output',type=Path,default=None)
    a=p.parse_args()
    root = project_root(__file__)
    a.notebook = a.notebook or find_input(root, "fire_seed_API.ipynb", "code")
    a.output = a.output or root / "results" / "ablations" / "spatial_penalty_factorial_results.csv"
    if a.root is None and a.archive is None:
        saved = project_directory(root, "fire_seed_outputs")
        if saved.is_dir():
            a.root = saved
        else:
            a.archive = find_input(root, "fire_seed_outputs.zip", "data", required=False)
            if a.archive is None:
                p.error("Put fire_seed_outputs or fire_seed_outputs.zip at the repo root or in data/.")
    if any(40<=n<=59 or 100<=n<=109 for n in a.seeds) and not a.development_check:
        p.error('Use --development-check to rerun development seeds')
    if len(set(a.seeds)) != len(a.seeds):
        p.error('--seeds contains duplicates.')
    if a.output.exists():
        p.error(f'Refusing to overwrite {a.output}')
    run(a)
if __name__=='__main__':main()
