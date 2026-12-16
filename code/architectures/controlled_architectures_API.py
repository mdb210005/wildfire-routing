import math
import networkx as nx

DEFAULT_MARGINS = {"reported": 0, "inferred": 1, "baseline": 1}


def _road_map(graph, world_state):
    if not isinstance(world_state, dict) or not isinstance(world_state.get('roads'), list):
        raise ValueError("world_state must have a 'roads' list")
    result = {}
    for r in world_state['roads']:
        edge = (r['start'], r['end'])
        if not graph.has_edge(*edge):
            raise ValueError(f"Road does not exist: {edge}")
        if edge in result:
            raise ValueError(f"Duplicate road observation: {edge}")
        if r.get('status') not in ('open', 'blocked', 'unknown'):
            raise ValueError(f"Invalid status on {edge}")
        h = r.get('hazard')
        if h is not None and (isinstance(h, bool) or not isinstance(h, (int,float)) or not 0 <= h <= 4):
            raise ValueError(f"Invalid hazard on {edge}")
        c = r.get('confidence')
        if c is not None and (isinstance(c, bool) or not isinstance(c, (int,float)) or not 0 <= c <= 1):
            raise ValueError(f"Invalid confidence on {edge}")
        age = r.get('age_minutes')
        if age is not None and (not isinstance(age, (int,float)) or age < 0):
            raise ValueError(f"Invalid evidence age on {edge}")
        result[edge] = r
    return result


def collect_road_evidence(graph, proximity_graph, world_state):
    """Use hazard 0 for roads without a report and keep their status unknown.
    proximity_graph is kept for existing callers.
    """
    observations = _road_map(graph, world_state)
    assessments = {}
    for edge in graph.edges():
        report = observations.get(edge)
        if report is None:
            assessments[edge] = dict(hazard=0, status='unknown', source='baseline',
                                     confidence=None, age_minutes=None, conflict=False)
        else:
            assessments[edge] = dict(hazard=report.get('hazard') if report.get('hazard') is not None else 0,
                                     status=report['status'], source='reported',
                                     confidence=report.get('confidence'),
                                     age_minutes=report.get('age_minutes'),
                                     conflict=bool(report.get('conflict',False)))
    return assessments


def build_hazard_bounds(road_evidence, source_margins=None, *,
                        low_confidence_threshold=0.7, stale_after_minutes=120,
                        confidence_margin=1, stale_margin=1, conflict_margin=1):
    """Build hazard bounds (note: NOT confidence intervals) for the earlier upper-bound planner."""
    margins = dict(DEFAULT_MARGINS)
    if source_margins is not None:
        margins.update(source_margins)
    bounds = {}
    for edge, r in road_evidence.items():
        point = r['hazard']
        base = margins['baseline'] if r['source']=='baseline' or r['status']=='unknown' else margins['reported']
        add = base
        if r.get('confidence') is not None and r['confidence'] < low_confidence_threshold:
            add += confidence_margin
        if r.get('age_minutes') is not None and r['age_minutes'] >= stale_after_minutes:
            add += stale_margin
        if r.get('conflict'):
            add += conflict_margin
        bounds[edge] = (max(0, point - add), min(4, point + add))
    return bounds


def _plan(graph, world_state, hazards, start, end):
    reports = _road_map(graph, world_state)
    allowed = graph.copy()
    allowed.remove_edges_from(edge for edge, r in reports.items() if r['status']=='blocked')
    if start not in allowed or end not in allowed or not nx.has_path(allowed,start,end):
        return None, None, None, None
    # Find the lowest hazard threshold that still allows a route.
    hvals = {e: float(hazards[e]) for e in allowed.edges()}
    best_graph = None
    max_h = None
    for threshold in sorted(set(hvals.values())):
        candidate = allowed.edge_subgraph([e for e,h in hvals.items() if h<=threshold]).copy()
        candidate.add_nodes_from(allowed.nodes())
        if nx.has_path(candidate, start, end):
            best_graph, max_h = candidate, threshold
            break
    if best_graph is None:
        return None,None,None,None
    # For integer 0--4 hazards, weighted Dijkstra encodes the lexicographic exposure
    # objective exactly for finite path lengths. Use the full graph travel-time sum as
    # an upper bound for each exposure component to avoid a weight collision.
    times=[float(data['travel_time']) for _,_,data in allowed.edges(data=True)]
    if any(not math.isfinite(t) or t<=0 for t in times):
        raise ValueError('All road travel times must be finite and positive')
    base = sum(times)+1
    def weight(u,v,attrs):
        h = hvals[(u,v)]
        # Noninteger hazard is conservatively placed in the next hazard tier.
        tier = math.ceil(h)
        return float(attrs['travel_time'])*(base**tier)
    route = nx.shortest_path(best_graph,start,end,weight=weight)
    edges=list(zip(route,route[1:]))
    time = sum(graph.edges[e]['travel_time'] for e in edges)
    # Keep the existing 4,3,2,1 exposure output format.
    exposure = [sum(graph.edges[e]['travel_time'] for e in edges if math.ceil(hazards[e]) == level)
                for level in (4,3,2,1)]
    return route, time, max(hazards[e] for e in edges), exposure


def plan_arch_2(graph, proximity_graph, world_state, start_node, exit_node):
    assessments = collect_road_evidence(graph, proximity_graph, world_state)
    return _plan(graph, world_state, {e: v['hazard'] for e,v in assessments.items()},start_node,exit_node)


def plan_arch_3(graph, world_state, hazard_bounds, start_node, exit_node):
    if set(hazard_bounds) != set(graph.edges()):
        raise ValueError('Hazard bounds must cover every road')
    return _plan(graph,world_state,{e: pair[1] for e,pair in hazard_bounds.items()},start_node,exit_node)
