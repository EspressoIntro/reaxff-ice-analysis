"""Fragment-level descriptors from the accepted ReaxFF bond graph."""
import math
from collections import Counter


KEY_FIELDS = ("trajectory_id", "timestep", "atom_ids")
CONTEXT_FIELDS = KEY_FIELDS + ("molecular_formula", "rule_classification",
                              "n_other", "n_missing_q")
FEATURES = (
    "n_C", "n_H", "n_O", "fragment_q", "q_min", "q_max", "q_std",
    "mean_q_C", "mean_q_H", "mean_q_O", "n_bonds", "bo_mean", "bo_max",
    "coord_mean", "coord_max", "surface_fraction", "z_span", "history_frames",
    "has_previous_frame", "bonds_formed", "bonds_lost", "mean_abs_delta_bo",
    "has_previous_charges", "delta_q_same_atoms",
)
FEATURE_FIELDS = CONTEXT_FIELDS + FEATURES


class FragmentFeatures:
    def __init__(self, trajectory_id):
        self.trajectory_id = trajectory_id.strip()
        if not self.trajectory_id:
            raise ValueError("Supply a unique trajectory ID for fragment features")
        self.previous_neighbors = {}
        self.previous_charges = {}

    def rows(self, frame, clusters):
        current_neighbors = {}
        current_charges = {}
        for cluster in clusters:
            atoms = sorted(cluster.atoms, key=lambda atom: atom.id)
            counts = Counter(atom.element for atom in atoms)
            charges = [atom.charge for atom in atoms]
            missing = sum(not math.isfinite(q) for q in charges)
            charge_sum = None if missing else math.fsum(charges)
            charge_std = None
            if charge_sum is not None:
                mean = charge_sum / len(atoms)
                charge_std = math.sqrt(math.fsum((q - mean)**2 for q in charges) / len(atoms))
            old_charges = [self.previous_charges.get(a.id, math.nan) for a in atoms]
            comparable_q = not missing and all(math.isfinite(q) for q in old_charges)
            bonds = {(atom.id, other): order for atom in atoms
                     for other, order in atom.bond_orders.items() if atom.id < other}
            known = all(atom.id in self.previous_neighbors for atom in atoms)
            previous = {}
            if known:
                # A lost bond crossing a split belongs to each resulting fragment.
                for atom in atoms:
                    for other, order in self.previous_neighbors[atom.id].items():
                        edge = (min(atom.id, other), max(atom.id, other))
                        previous[edge] = order
            retained = previous.keys() & bonds.keys()
            row = {
                "trajectory_id": self.trajectory_id, "timestep": frame.step,
                "atom_ids": ";".join(str(a.id) for a in atoms),
                "molecular_formula": cluster.molecular_formula,
                "rule_classification": cluster.classification.value,
                "n_other": len(atoms) - sum(counts[e] for e in ("C", "H", "O")),
                "n_missing_q": missing,
                "fragment_q": charge_sum,
                "q_min": None if missing else min(charges),
                "q_max": None if missing else max(charges),
                "q_std": charge_std,
                "n_bonds": len(bonds),
                "bo_mean": math.fsum(bonds.values()) / len(bonds) if bonds else 0.0,
                "bo_max": max(bonds.values(), default=0.0),
                "coord_mean": 2 * len(bonds) / len(atoms),
                "coord_max": max(a.coordination for a in atoms),
                "surface_fraction": cluster.surface_analysis["surface_fraction"],
                "z_span": cluster.surface_analysis["z_span"],
                "history_frames": cluster.history_frames,
                "has_previous_frame": int(known),
                "bonds_formed": len(bonds.keys() - previous.keys()) if known else 0,
                "bonds_lost": len(previous.keys() - bonds.keys()) if known else 0,
                "mean_abs_delta_bo": (math.fsum(abs(bonds[e] - previous[e]) for e in retained)
                                      / len(retained)) if retained else 0.0,
                "has_previous_charges": int(comparable_q),
                "delta_q_same_atoms": charge_sum - math.fsum(old_charges) if comparable_q else 0.0,
            }
            for element in ("C", "H", "O"):
                row["n_" + element] = count = counts[element]
                values = [a.charge for a in atoms if a.element == element]
                mean_charge = math.fsum(values) / count if count and all(map(math.isfinite, values)) else None
                row["mean_q_" + element] = mean_charge if count else 0.0
            current_neighbors.update((a.id, a.bond_orders) for a in atoms)
            current_charges.update((a.id, a.charge) for a in atoms)
            yield row
        self.previous_neighbors = current_neighbors
        self.previous_charges = current_charges
