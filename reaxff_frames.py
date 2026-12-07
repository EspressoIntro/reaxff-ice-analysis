"""Read matching LAMMPS dump and ReaxFF bonds frames by timestep and atom ID."""
import math
from dataclasses import dataclass


def finite_charge(token):
    try:
        result = float(token)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


@dataclass
class DumpFrame:
    step: int
    box: tuple
    periodic: tuple
    tilted: bool
    atoms: list


@dataclass
class BondFrame:
    step: int
    neighbors: dict
    charges: dict


def _check_header(handle, prefix):
    line = handle.readline()
    if not line.startswith(prefix):
        raise ValueError(f"{handle.name}: expected {prefix}, got {line.strip()!r}")
    return line


def dump_frames(path, stride=1):
    if stride < 1:
        raise ValueError("Trajectory stride must be positive")
    with open(path) as handle:
        frame_index = 0
        last_step = None
        for line in handle:
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            step = int(handle.readline())
            if last_step is not None and step <= last_step:
                raise ValueError(f"{path}: repeated or decreasing timestep {step}")
            last_step = step
            _check_header(handle, "ITEM: NUMBER OF ATOMS")
            count = int(handle.readline())
            box_fields = _check_header(handle, "ITEM: BOX BOUNDS").split()[3:]
            bounds = [handle.readline().split() for _ in range(3)]
            if any(len(row) < 2 for row in bounds):
                raise ValueError(f"{path}: incomplete box at timestep {step}")
            box = tuple(float(value) for row in bounds for value in row[:2])
            if not all(math.isfinite(v) for v in box):
                raise ValueError(f"{path}: nonfinite box at timestep {step}")
            tilted = any(len(row) > 2 for row in bounds)
            flags = [s for s in box_fields if len(s) == 2 and all(c in "pfsm" for c in s)]
            periodic = tuple(s == "pp" for s in flags) if len(flags) == 3 else (True, True, True)
            columns = _check_header(handle, "ITEM: ATOMS").split()[2:]
            col = {name: i for i, name in enumerate(columns)}
            missing = set(("id", "type", "x", "y", "z")) - col.keys()
            if missing:
                raise ValueError(f"{path}: missing dump columns {sorted(missing)}")
            selected = frame_index % stride == 0
            frame_index += 1
            atoms = []
            seen = set()
            for _ in range(count):
                line = handle.readline()
                if not line or line.startswith("ITEM:"):
                    raise ValueError(f"{path}: truncated atom list at timestep {step}")
                if not selected:
                    continue
                parts = line.split()
                atom_id = int(parts[col["id"]])
                if atom_id in seen:
                    raise ValueError(f"{path}: duplicate atom {atom_id} at timestep {step}")
                seen.add(atom_id)
                qi = col.get("q")
                q = finite_charge(parts[qi]) if qi is not None and qi < len(parts) else math.nan
                position = tuple(float(parts[col[d]]) for d in ("x", "y", "z"))
                if not all(math.isfinite(v) for v in position):
                    raise ValueError(f"{path}: nonfinite position for atom {atom_id} at timestep {step}")
                atoms.append({"id": atom_id, "type": int(parts[col["type"]]),
                              "position": position, "charge": q})
            if selected:
                yield DumpFrame(step, box, periodic, tilted, atoms)


def bond_frames(path):
    frame = None
    tail = None
    with open(path) as handle:
        for line_number, line in enumerate(handle, 1):
            fields = line.split()
            if not fields:
                continue
            if line.lstrip().startswith("#"):
                words = line.lstrip().lstrip("#").strip().lower().split()
                if words[:1] == ["timestep"]:
                    step = int(words[1])
                    if frame is not None:
                        if step <= frame.step:
                            raise ValueError(f"{path}: repeated or decreasing bonds timestep {step}")
                        yield frame
                    frame = BondFrame(step, {}, {})
                    tail = None
                elif words[:3] == ["id", "type", "nb"] and "mol" in words:
                    # Neighbor IDs and the bond orders each occupy nb fields. Some
                    # exporters omit q. Read its named position among the trailing fields.
                    after_mol = words[words.index("mol") + 1:]
                    tail = [word for word in after_mol
                            if not word.startswith("bo_") and word not in ("...", "…")]
                continue
            if frame is None:
                continue
            try:
                atom_id, nb = int(fields[0]), int(fields[2])
                after_bonds = 4 + 2 * nb
                if nb < 0 or len(fields) < after_bonds:
                    raise ValueError("incomplete neighbor list")
                if atom_id in frame.neighbors:
                    raise ValueError("duplicate atom ID")
                pairs = [(int(fields[3+j]), float(fields[4+nb+j])) for j in range(nb)]
                if any(not math.isfinite(bo) for _, bo in pairs):
                    raise ValueError("nonfinite bond order")
                frame.neighbors[atom_id] = pairs
                extra = fields[after_bonds:]
                if tail is None:
                    # Canonical headerless fix reaxff/bonds row ends in abo, nlp, q.
                    q_index = 2 if len(extra) == 3 else None
                else:
                    q_index = tail.index("q") if "q" in tail else None
                if q_index is not None and q_index < len(extra):
                    q = finite_charge(extra[q_index])
                    if math.isfinite(q):
                        frame.charges[atom_id] = q
            except (IndexError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}, timestep {frame.step}: {error}") from error
    if frame is not None:
        yield frame


def matched_frames(dump_path, bond_path, stride=1):
    bonds = bond_frames(bond_path)
    current = next(bonds, None)
    for frame in dump_frames(dump_path, stride):
        while current is not None and current.step < frame.step:
            current = next(bonds, None)
        if current is None or current.step != frame.step:
            raise ValueError(f"No matching bonds frame for dump timestep {frame.step}; "
                             "check the output intervals and stage boundaries.")
        ids = {a["id"] for a in frame.atoms}
        if ids != current.neighbors.keys():
            missing = sorted(ids - current.neighbors.keys())
            extra = sorted(current.neighbors.keys() - ids)
            raise ValueError(f"Incomplete atom match at timestep {frame.step}: "
                             f"missing bonds rows {missing[:8]}, extra rows {extra[:8]}")
        if any(other not in ids for pairs in current.neighbors.values() for other, _ in pairs):
            raise ValueError(f"Bond references an unknown atom at timestep {frame.step}")
        yield frame, current


def resolve_charges(frame, bonds):
    counts = {"trajectory": 0, "bonds": 0, "missing": 0}
    differences = []
    for atom in frame.atoms:
        q = atom["charge"]
        bond_q = bonds.charges.get(atom["id"], math.nan)
        if math.isfinite(q):
            source = "trajectory"
            if math.isfinite(bond_q):
                differences.append(abs(q - bond_q))
        elif math.isfinite(bond_q):
            atom["charge"] = bond_q
            source = "bonds"
        else:
            source = "missing"
        atom["charge_source"] = source
        counts[source] += 1
    total = math.fsum(a["charge"] for a in frame.atoms)
    return {"timestep": frame.step, "n_atoms": len(frame.atoms),
            "n_q_trajectory": counts["trajectory"], "n_q_bonds": counts["bonds"],
            "n_q_missing": counts["missing"], "n_q_in_both": len(differences),
            "sum_reaxff_q_e": f"{total:.8f}" if math.isfinite(total) else "",
            "max_abs_dump_bonds_delta_e": f"{max(differences):.8f}" if differences else ""}
