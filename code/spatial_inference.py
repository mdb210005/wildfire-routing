import ast
import json
import math
from pathlib import Path
import zipfile


CONDITIONS = ('fresh','stale','conflicting')


DENSITIES = ('sparse','medium','dense')


def load_coordinates(notebook):
    doc=json.loads(Path(notebook).read_text(encoding='utf-8-sig'))
    for cell in doc['cells']:
        s=''.join(cell.get('source',[]))
        tree=ast.parse(s) if 'benchmark_positions =' in s else None
        if tree is None:continue
        for stmt in tree.body:
            if isinstance(stmt,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='benchmark_positions' for t in stmt.targets):
                loc=ast.literal_eval(stmt.value)
                lon0=sum(v[0] for v in loc.values())/len(loc)
                lat0=sum(v[1] for v in loc.values())/len(loc)
                R=6371000.0
                return {int(k):(R*math.radians(v[0]-lon0)*math.cos(math.radians(lat0)),
                                R*math.radians(v[1]-lat0)) for k,v in loc.items()}
    raise ValueError('Could not locate benchmark_positions in '+str(notebook))


class Data:
    def __init__(self,root=None,archive=None):
        self.root=Path(root) if root else None
        self.zip=zipfile.ZipFile(archive) if archive else None
        if self.zip:
            self.names=set(self.zip.namelist())
            self.prefix='fire_seed_outputs/' if any(n.startswith('fire_seed_outputs/') for n in self.names) else ''
    def json(self,path):
        if self.zip:
            return json.loads(self.zip.read(self.prefix+path))
        return json.loads((self.root/path).read_text(encoding='utf-8-sig'))


def predict(edges, reports, midpoints, radius_m, age_half_life_min):
    """Predict using only reported hazard, age, confidence, and road proximity.

    Direct predictions retained as floor; high reports provide a 
    one-hop *risk warning* to nearby directed roads. Does not use ground-truth hazards.
    """
    result={}
    for edge in edges:
        obs=reports.get(edge)
        base=float(obs['hazard']) if obs and obs.get('hazard') is not None else 0.0
        influence=0.0
        nearest=None
        for source,report in reports.items():
            if source==edge or report.get('hazard') is None:continue
            h=float(report['hazard'])
            if h<=0:continue
            dist=math.dist(midpoints[edge],midpoints[source])
            if dist>=radius_m:continue
            age=float(report.get('age_minutes') or 0.0)
            conf=float(report.get('confidence') if report.get('confidence') is not None else 1.0)
            reliability=conf * (0.5 ** (age / age_half_life_min))
            candidate=h * reliability * (1.0-dist/radius_m)
            if candidate>influence:
                influence=candidate
                nearest=source
        result[edge]=(max(base,influence),base,influence,nearest)
    return result
