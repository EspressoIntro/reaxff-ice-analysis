"""Neutral Gasteiger reference calculated by an external LUNAR checkout."""
import importlib
import math
import sys
from collections import deque
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace


def qtext(value):
    return f"{value:.8f}" if math.isfinite(value) else ""


def cho_connectivity(atoms):
    if len(atoms) != 3 or {a.element for a in atoms} != {"C", "H", "O"}:
        return ""
    centers = [a.element for a in atoms if a.coordination == 2]
    if len(centers) != 1:
        return "other"
    return {"C": "H-C-O", "O": "H-O-C", "H": "C-H-O"}[centers[0]]


class _Log:
    def __init__(self):
        self.converged = False
        self.warnings = []

    def out(self, message):
        if "method converged" in message:
            self.converged = True

    def warn(self, message):
        self.warnings.append(message)

    def error(self, message):
        raise ValueError(message)


def _ring_sizes(graph, edge_count):
    """Return per-atom ring sizes for a tree or a single cycle with branches."""
    size = len(graph)
    if edge_count == size - 1:
        return [0] * size
    if edge_count != size:
        return None
    degree = [len(graph[i]) for i in range(size)]
    queue = deque(i for i in range(size) if degree[i] == 1)
    while queue:
        i = queue.popleft()
        degree[i] = 0
        for j in graph[i]:
            if degree[j] > 1:
                degree[j] -= 1
                if degree[j] == 1:
                    queue.append(j)
    ring = sum(d > 1 for d in degree)
    return [ring if d > 1 else 0 for d in degree]


class LunarReference:
    def __init__(self, checkout):
        root = Path(checkout).expanduser().resolve()
        self.chargefile = root / "frc_files/Gasteiger_parameters.txt"
        if not self.chargefile.is_file() or not (root / "src/atom_typing/hybridization.py").is_file():
            raise ValueError(f"--lunar-dir must point to the LUNAR repository root: {root}")
        sys.path.insert(0, str(root))
        hybrid = importlib.import_module("src.atom_typing.hybridization")
        algo = importlib.import_module("src.atom_typing.Gasteiger.Gasteiger_algorithm")
        reader = importlib.import_module("src.atom_typing.Gasteiger.read_parameters")
        for module in (hybrid, algo, reader):
            if root not in Path(module.__file__).resolve().parents:
                raise ValueError(f"{module.__name__} was imported from a different checkout")
        self.assign_hybridization = hybrid.partially_topological_partially_geometric
        self.compute_charges = algo.compute_charges
        self.parameters = reader.read(self.chargefile)

    @lru_cache(maxsize=1024)
    def _calculate(self, types, edges):
        # After typing, LUNAR depends only on these element/type pairs and edges.
        atoms = {i: SimpleNamespace(element=e, hybridization=h)
                 for i, (e, h) in enumerate(types)}
        bonds = {i: SimpleNamespace(atomids=edge) for i, edge in enumerate(edges)}
        log = _Log()
        self.compute_charges(SimpleNamespace(atoms=atoms, bonds=bonds), self.chargefile, log)
        values = tuple(atoms[i].charge for i in range(len(atoms)))
        if log.warnings or not log.converged or not all(math.isfinite(q) for q in values):
            return (), "reference_failed"
        if abs(math.fsum(values)) > 1e-7:
            return (), "reference_failed"
        return values, "ok"

    def reference(self, atoms, frame):
        # atoms have stable ordering within this call. Types and indexed edges form
        # the cache key even for fragments sharing a formula but differing in bonds.
        n = len(atoms)
        if n == 1:
            return (), (), "isolated_atom"
        if frame.tilted:
            return (), (), "triclinic_cell"
        indices = {a.id: i for i, a in enumerate(atoms)}
        graph = {i: sorted(indices[j] for j in a.bond_orders) for i, a in enumerate(atoms)}
        edges = tuple((i,j) for i in range(n) for j in graph[i] if i < j)
        rings = _ring_sizes(graph, len(edges))
        if rings is None:
            return (), (), "polycyclic_topology"

        if n == 2:
            elements = sorted(a.element for a in atoms)
            if elements == ["C", "O"]:
                hybrid = ("Sp1", "Sp1")
                method = "ok_CO_template"
            elif elements == ["H", "H"]:
                hybrid = ("Terminal", "Terminal")
                method = "ok_H2_template"
            else:
                return (), (), "no_diatomic_template"
        else:
            lengths = [frame.box[i+1]-frame.box[i] for i in (0,2,4)]
            if any(length <= 0 for length in lengths):
                return (), (), "invalid_box"
            positions = [tuple((v-frame.box[2*d]) % lengths[d] if frame.periodic[d] else v
                               for d, v in enumerate(a.position)) for a in atoms]
            for i, j in edges:
                delta = [positions[i][d]-positions[j][d] for d in range(3)]
                for d in range(3):
                    if frame.periodic[d]:
                        delta[d] -= round(delta[d]/lengths[d])*lengths[d]
                if sum(x*x for x in delta) < 1e-12:
                    return (), (), "degenerate_geometry"
            model_atoms = {i: SimpleNamespace(element=a.element, nb=len(graph[i]), ring=rings[i],
                                              x=positions[i][0], y=positions[i][1], z=positions[i][2])
                           for i, a in enumerate(atoms)}
            bounds = [f"0 {length}" if periodic else "0 inf"
                      for length, periodic in zip(lengths, frame.periodic)]
            model = SimpleNamespace(atoms=model_atoms, graph=graph,
                                    bonds={i: SimpleNamespace(atomids=e) for i,e in enumerate(edges)},
                                    xbox_line=bounds[0], ybox_line=bounds[1], zbox_line=bounds[2])
            self.assign_hybridization(model, _Log())
            hybrid = tuple(model_atoms[i].hybridization for i in range(n))
            method = "ok"
        types = tuple((a.element, h) for a, h in zip(atoms, hybrid))
        if any(h not in self.parameters.get(e, {}) for e,h in types):
            return (), hybrid, "missing_parameters"
        values, status = self._calculate(types, edges)
        return values, hybrid, method if status == "ok" else status

    def rows(self, cluster, frame):
        atoms = sorted(cluster.atoms, key=lambda a: (a.element, a.id))
        values, hybrid, status = self.reference(atoms, frame)
        residuals = []
        if values and math.isfinite(cluster.total_charge):
            mean_delta = (cluster.total_charge - math.fsum(values)) / len(atoms)
            residuals = [a.charge - ref - mean_delta for a,ref in zip(atoms, values)]
        rms = math.sqrt(math.fsum(x*x for x in residuals)/len(atoms)) if residuals else math.nan
        topology = cho_connectivity(atoms)
        formula = cluster.molecular_formula
        for i, atom in enumerate(atoms):
            yield {"timestep": frame.step, "cluster_id": cluster.cluster_id,
                   "molecular_formula": formula, "cho_connectivity": topology,
                   "atom_id": atom.id, "element": atom.element, "charge_source": atom.charge_source,
                   "q_reaxff_e": qtext(atom.charge), "fragment_q_reaxff_e": qtext(cluster.total_charge),
                   "reference_status": status, "hybridization": hybrid[i] if hybrid else "",
                   "q_gasteiger_neutral_e": qtext(values[i]) if values else "",
                   "centered_delta_e": qtext(residuals[i]) if residuals else "",
                   "fragment_centered_rms_e": qtext(rms)}
