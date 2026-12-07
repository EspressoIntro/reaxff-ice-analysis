#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summarize ReaxFF trajectory ensembles by collision energy.

Input is a manifest CSV with one row per trajectory:
    energy,run,surface_csv,evolution_csv

The script requires exactly --expected-runs trajectories for every energy unless
--allow-incomplete is supplied. It tracks the projectile carbon atom through the
surface-analysis CSV, assigns one stable end-state channel per trajectory from the
modal state in the final N analyzed frames, and aggregates species inventories,
H2O dissociation metrics, branching fractions, and Wilson confidence intervals.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

Z95 = 1.959963984540054


@dataclass(frozen=True)
class ManifestCase:
    energy: str
    run: int
    surface_csv: Path
    evolution_csv: Path
    charge_comparison_csv: Optional[Path] = None


@dataclass
class ProjectileState:
    timestep: int
    formula: str
    classification: str
    charge: Optional[float]
    confidence: float
    temporal_stability: float
    location: str
    monolayers_from_top: float
    atom_ids: str
    warnings: str
    cho_connectivity: str = ""


def to_int(value: object, default: int = 0) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return default


def to_float(value: object, default: float = 0.0) -> float:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return default


def parse_atom_ids(text: str) -> Tuple[int, ...]:
    out: List[int] = []
    for token in (text or "").replace(",", ";").split(";"):
        token = token.strip()
        if not token:
            continue
        try:
            out.append(int(token))
        except ValueError:
            pass
    return tuple(out)


def safe_label(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")


def energy_value(label: str) -> float:
    """Extract the numeric collision energy from labels such as 1eV or 10 eV."""
    match = re.search(r"[-+]?\d+(?:\.\d+)?", str(label))
    return float(match.group(0)) if match else math.inf


def energy_sort_key(label: str) -> Tuple[float, str]:
    return (energy_value(label), str(label))


def formula_contains_carbon(formula: str) -> bool:
    # Molecular formulas from the analyzer are element-count strings such as
    # C, CH2O2, C2H2O3. Match an elemental C token, not arbitrary lowercase c.
    return bool(re.search(r"(?:^|[A-Z])C(?:\d*|(?=[A-Z]|$))", formula or ""))


def read_manifest(path: Path) -> List[ManifestCase]:
    cases: List[ManifestCase] = []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"energy", "run", "surface_csv", "evolution_csv"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            cases.append(
                ManifestCase(
                    energy=(row["energy"] or "").strip(),
                    run=to_int(row["run"], -1),
                    surface_csv=Path((row["surface_csv"] or "").strip()),
                    evolution_csv=Path((row["evolution_csv"] or "").strip()),
                    charge_comparison_csv=Path(row["charge_comparison_csv"])
                    if row.get("charge_comparison_csv") else None,
                )
            )
    return cases


def validate_manifest(cases: Sequence[ManifestCase], expected_runs: int, allow_incomplete: bool) -> None:
    if not cases:
        raise ValueError("Manifest contains no trajectories")
    seen: set[Tuple[str, int]] = set()
    by_energy: Dict[str, List[int]] = defaultdict(list)
    problems: List[str] = []
    for case in cases:
        key = (case.energy, case.run)
        if key in seen:
            problems.append(f"duplicate manifest entry: energy={case.energy} run={case.run}")
        seen.add(key)
        by_energy[case.energy].append(case.run)
        if case.run < 1:
            problems.append(f"invalid run number: energy={case.energy} run={case.run}")
        for label, path in (("surface", case.surface_csv), ("evolution", case.evolution_csv)):
            if not path.is_file() or path.stat().st_size == 0:
                problems.append(f"missing/empty {label} CSV: energy={case.energy} run={case.run}: {path}")
        if case.charge_comparison_csv is not None and not case.charge_comparison_csv.is_file():
            problems.append(f"missing charge comparison for {case.energy} run {case.run}: {case.charge_comparison_csv}")

    for energy, runs in sorted(by_energy.items(), key=lambda item: energy_sort_key(item[0])):
        unique = sorted(set(runs))
        expected = list(range(1, expected_runs + 1))
        if unique != expected:
            missing = sorted(set(expected) - set(unique))
            extra = sorted(set(unique) - set(expected))
            msg = f"{energy}: expected runs 1-{expected_runs}; missing={missing}; extra={extra}"
            if allow_incomplete:
                print(f"[WARN] {msg}", file=sys.stderr)
            else:
                problems.append(msg)

    if len(by_energy) < 2 and not allow_incomplete:
        problems.append("Provide at least two energies, or use --allow-incomplete for a single-energy summary")

    if problems:
        raise ValueError("Manifest validation failed:\n  - " + "\n  - ".join(problems))


def read_evolution(path: Path) -> Tuple[List[int], Dict[int, Counter]]:
    by_t: Dict[int, Counter] = defaultdict(Counter)
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"timestep", "species", "total_count"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            timestep = to_int(row["timestep"])
            species = (row["species"] or "").strip()
            formula = species.split("_", 1)[0]
            by_t[timestep][formula] += to_int(row["total_count"])
    timesteps = sorted(by_t)
    if not timesteps:
        raise ValueError(f"{path}: no evolution rows")
    return timesteps, by_t


def infer_projectile_id(rows_first_timestep: Sequence[dict]) -> int:
    candidates: List[int] = []
    for row in rows_first_timestep:
        ids = parse_atom_ids(row.get("atom_ids") or "")
        formula = (row.get("molecular_formula") or "").strip()
        elements = [x.strip() for x in (row.get("elements") or "").split(";") if x.strip()]
        if len(ids) == 1 and (formula == "C" or elements == ["C"]):
            candidates.append(ids[0])
    if not candidates:
        raise ValueError("Could not infer projectile C atom ID from first surface-analysis frame")
    return max(candidates)


def read_projectile_states(path: Path, requested_projectile_id: Optional[int]) -> Tuple[int, List[ProjectileState]]:
    projectile_id = requested_projectile_id
    if projectile_id is None:
        first_step, first_rows = None, []
        with path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                step = int(row["timestep"])
                if first_step is None or step < first_step:
                    first_step, first_rows = step, []
                if first_step == step:
                    first_rows.append(row)
        projectile_id = infer_projectile_id(first_rows)

    # Retain only the projectile rows from the potentially large surface CSV.
    rows_by_t = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"timestep", "molecular_formula", "classification", "total_charge", "location", "atom_ids"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            if projectile_id in parse_atom_ids(row.get("atom_ids") or ""):
                step = int(row["timestep"])
                if step in rows_by_t:
                    raise ValueError(f"{path}: projectile {projectile_id} appears in multiple clusters at timestep {step}")
                rows_by_t[step] = row

    states: List[ProjectileState] = []
    for timestep, row in sorted(rows_by_t.items()):
        charge = to_float(row.get("total_charge"), math.nan)
        states.append(
            ProjectileState(
                timestep=timestep,
                formula=(row.get("molecular_formula") or "").strip(),
                classification=(row.get("classification") or "").strip(),
                charge=charge if math.isfinite(charge) else None,
                confidence=to_float(row.get("confidence")),
                temporal_stability=to_float(row.get("temporal_stability")),
                location=(row.get("location") or "").strip(),
                monolayers_from_top=to_float(row.get("monolayers_from_top")),
                atom_ids=(row.get("atom_ids") or "").strip(),
                warnings=(row.get("warnings") or "").strip(),
                cho_connectivity=(row.get("cho_connectivity") or "").strip(),
            )
        )
    if not states:
        raise ValueError(f"{path}: projectile {projectile_id} not found in any frame")
    return projectile_id, states


def final_charge_comparison(path, projectile_id, state):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = (r for r in csv.DictReader(handle) if int(r["timestep"]) == state.timestep
                and int(r["atom_id"]) == projectile_id)
        result = next(rows, None)
        if result is None or next(rows, None) is not None or result["molecular_formula"] != state.formula:
            raise ValueError(f"{path}: could not match a unique charge comparison to projectile "
                             f"{projectile_id} at timestep {state.timestep}")
    return {"projectile_charge_comparison_timestep": state.timestep,
            "projectile_atom_reaxff_q_e": result["q_reaxff_e"],
            "projectile_atom_gasteiger_neutral_q_e": result["q_gasteiger_neutral_e"],
            "projectile_fragment_centered_rms_e": result["fragment_centered_rms_e"],
            "projectile_reference_status": result["reference_status"]}


def stable_tail_assignment(states: Sequence[ProjectileState], tail_frames: int) -> Tuple[ProjectileState, float, List[int]]:
    tail = list(states[-max(1, tail_frames):])
    counts = Counter((s.formula, s.classification, s.location) for s in tail)
    max_count = max(counts.values())
    tied = {k for k, v in counts.items() if v == max_count}
    # Deterministic tie break: choose the tied state occurring latest in time.
    chosen_key = next((
        (s.formula, s.classification, s.location)
        for s in reversed(tail)
        if (s.formula, s.classification, s.location) in tied
    ))
    chosen = next(s for s in reversed(tail) if (s.formula, s.classification, s.location) == chosen_key)
    return chosen, max_count / len(tail), [s.timestep for s in tail]


def compress_transitions(states: Sequence[ProjectileState], energy: str, run: int) -> List[dict]:
    rows: List[dict] = []
    previous: Optional[Tuple[str, str, str]] = None
    for state in states:
        key = (state.formula, state.classification, state.location)
        if key == previous:
            continue
        rows.append({
            "energy": energy,
            "run": run,
            "timestep": state.timestep,
            "formula": state.formula,
            "classification": state.classification,
            "location": state.location,
            "total_charge": state.charge,
            "confidence": state.confidence,
            "temporal_stability": state.temporal_stability,
            "monolayers_from_top": state.monolayers_from_top,
            "atom_ids": state.atom_ids,
            "warnings": state.warnings,
        })
        previous = key
    return rows


def wilson_interval(successes: int, n: int, z: float = Z95) -> Tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z / denom * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, center - half), min(1.0, center + half)


def mean_sd_sem(values: Sequence[float]) -> Tuple[float, float, float]:
    if not values:
        return math.nan, math.nan, math.nan
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    sem = sd / math.sqrt(len(values)) if values else math.nan
    return mean, sd, sem


def write_csv(path: Path, rows: Sequence[dict], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)


def analyze_case(case: ManifestCase, projectile_id: Optional[int], tail_frames: int) -> Tuple[dict, List[dict], List[dict]]:
    evo_ts, evo = read_evolution(case.evolution_csv)
    pid, states = read_projectile_states(case.surface_csv, projectile_id)
    stable, stable_fraction, tail_ts = stable_tail_assignment(states, tail_frames)
    final_state = states[-1]

    t0, tF = evo_ts[0], evo_ts[-1]
    initial, final = evo[t0], evo[tF]
    all_formulas = sorted({formula for t in evo_ts for formula in evo[t]})
    species_rows: List[dict] = []
    for formula in all_formulas:
        series = [evo[t].get(formula, 0) for t in evo_ts]
        species_rows.append({
            "energy": case.energy,
            "run": case.run,
            "formula": formula,
            "initial_count": series[0],
            "final_count": series[-1],
            "net_change": series[-1] - series[0],
            "minimum_count": min(series),
            "maximum_count": max(series),
            "formed_in_run": int(series[-1] - series[0] > 0),
            "present_final": int(series[-1] > 0),
            "carbon_containing": int(formula_contains_carbon(formula)),
        })

    h2o = [evo[t].get("H2O", 0) for t in evo_ts]
    row = {
        "energy": case.energy,
        "run": case.run,
        "surface_csv": str(case.surface_csv),
        "evolution_csv": str(case.evolution_csv),
        "projectile_id": pid,
        "initial_timestep": t0,
        "final_timestep": tF,
        "n_analyzed_timesteps": len(evo_ts),
        "projectile_frames_found": len(states),
        "projectile_final_formula": final_state.formula,
        "projectile_final_classification": final_state.classification,
        "projectile_final_location": final_state.location,
        "projectile_final_charge": final_state.charge,
        "projectile_final_cho_connectivity": final_state.cho_connectivity,
        "projectile_final_confidence": final_state.confidence,
        "projectile_final_temporal_stability": final_state.temporal_stability,
        "projectile_final_monolayers_from_top": final_state.monolayers_from_top,
        "projectile_stable_formula": stable.formula,
        "projectile_stable_classification": stable.classification,
        "projectile_stable_location": stable.location,
        "projectile_stable_charge": stable.charge,
        "projectile_stable_tail_fraction": stable_fraction,
        "tail_timesteps": ";".join(str(t) for t in tail_ts),
        "H2O_initial": h2o[0],
        "H2O_final": h2o[-1],
        "H2O_minimum": min(h2o),
        "H2O_permanent_drop": h2o[0] - h2o[-1],
        "H2O_maximum_temporary_drop": h2o[0] - min(h2o),
        "H2O_recovered_after_minimum": h2o[-1] - min(h2o),
        "stable_channel_formula_class": f"{stable.formula}|{stable.classification}",
        "stable_outcome_formula_class_location": f"{stable.formula}|{stable.classification}|{stable.location}",
        "has_warnings_final": int(bool(final_state.warnings.strip())),
        "final_warnings": final_state.warnings,
    }
    if case.charge_comparison_csv is not None:
        row.update(final_charge_comparison(case.charge_comparison_csv, pid, final_state))
    return row, species_rows, compress_transitions(states, case.energy, case.run)


def summarize_branching(trajectory_rows: Sequence[dict], key: str, output_name: str) -> List[dict]:
    by_energy: Dict[str, List[dict]] = defaultdict(list)
    for row in trajectory_rows:
        by_energy[row["energy"]].append(row)
    output: List[dict] = []
    for energy in sorted(by_energy, key=energy_sort_key):
        rows = by_energy[energy]
        counts = Counter(str(row[key]) for row in rows)
        n = len(rows)
        for channel, count in counts.most_common():
            lo, hi = wilson_interval(count, n)
            p = count / n
            se = math.sqrt(p * (1.0 - p) / n) if n else math.nan
            output.append({
                "energy": energy,
                output_name: channel,
                "count": count,
                "n_trajectories": n,
                "branching_fraction": p,
                "binomial_standard_error": se,
                "wilson95_lower": lo,
                "wilson95_upper": hi,
            })
    return output


def summarize_species(species_rows: Sequence[dict]) -> List[dict]:
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for row in species_rows:
        grouped[(row["energy"], row["formula"])].append(row)
    out: List[dict] = []
    for (energy, formula), rows in sorted(grouped.items(), key=lambda item: (energy_sort_key(item[0][0]), item[0][1])):
        n = len(rows)
        vals_by_metric = {
            "initial": [float(r["initial_count"]) for r in rows],
            "final": [float(r["final_count"]) for r in rows],
            "net": [float(r["net_change"]) for r in rows],
            "minimum": [float(r["minimum_count"]) for r in rows],
            "maximum": [float(r["maximum_count"]) for r in rows],
        }
        result: Dict[str, object] = {
            "energy": energy,
            "formula": formula,
            "n_trajectories": n,
            "carbon_containing": int(formula_contains_carbon(formula)),
        }
        for label, vals in vals_by_metric.items():
            mean, sd, sem = mean_sd_sem(vals)
            result[f"{label}_mean"] = mean
            result[f"{label}_sd"] = sd
            result[f"{label}_sem"] = sem
        formed = sum(int(r["formed_in_run"]) for r in rows)
        present = sum(int(r["present_final"]) for r in rows)
        flo, fhi = wilson_interval(formed, n)
        plo, phi = wilson_interval(present, n)
        result.update({
            "formed_runs": formed,
            "formation_fraction": formed / n if n else math.nan,
            "formation_wilson95_lower": flo,
            "formation_wilson95_upper": fhi,
            "present_final_runs": present,
            "present_final_fraction": present / n if n else math.nan,
            "present_final_wilson95_lower": plo,
            "present_final_wilson95_upper": phi,
        })
        out.append(result)
    return out


def summarize_h2o(trajectory_rows: Sequence[dict]) -> List[dict]:
    metrics = [
        "H2O_initial", "H2O_final", "H2O_minimum", "H2O_permanent_drop",
        "H2O_maximum_temporary_drop", "H2O_recovered_after_minimum"
    ]
    by_energy: Dict[str, List[dict]] = defaultdict(list)
    for row in trajectory_rows:
        by_energy[row["energy"]].append(row)
    out: List[dict] = []
    for energy in sorted(by_energy, key=energy_sort_key):
        rows = by_energy[energy]
        n = len(rows)
        for metric in metrics:
            vals = [float(r[metric]) for r in rows]
            mean, sd, sem = mean_sd_sem(vals)
            out.append({
                "energy": energy,
                "metric": metric,
                "n_trajectories": n,
                "mean": mean,
                "sd": sd,
                "sem": sem,
                "median": statistics.median(vals),
                "minimum": min(vals),
                "maximum": max(vals),
                "runs_gt_zero": sum(v > 0 for v in vals),
                "fraction_gt_zero": sum(v > 0 for v in vals) / n if n else math.nan,
            })
    return out


def compare_channels(branch_rows: Sequence[dict], channel_field: str) -> List[dict]:
    """Return every pairwise energy comparison for each branching channel."""
    energies = sorted({str(r["energy"]) for r in branch_rows}, key=energy_sort_key)
    if len(energies) < 2:
        return []
    lookup = {(str(r["energy"]), str(r[channel_field])): r for r in branch_rows}
    totals = {
        energy: max(int(r["n_trajectories"]) for r in branch_rows if str(r["energy"]) == energy)
        for energy in energies
    }
    channels = sorted({str(r[channel_field]) for r in branch_rows})
    out: List[dict] = []
    for i, e1 in enumerate(energies[:-1]):
        for e2 in energies[i + 1:]:
            for channel in channels:
                r1 = lookup.get((e1, channel))
                r2 = lookup.get((e2, channel))
                n1, n2 = totals[e1], totals[e2]
                c1 = int(r1["count"]) if r1 else 0
                c2 = int(r2["count"]) if r2 else 0
                p1, p2 = c1 / n1, c2 / n2
                lo1, hi1 = wilson_interval(c1, n1)
                lo2, hi2 = wilson_interval(c2, n2)
                out.append({
                    channel_field: channel,
                    "energy_1": e1,
                    "count_1": c1,
                    "n_1": n1,
                    "fraction_1": p1,
                    "energy_2": e2,
                    "count_2": c2,
                    "n_2": n2,
                    "fraction_2": p2,
                    "fraction_difference_energy2_minus_energy1": p2 - p1,
                    "newcombe95_lower": lo2 - hi1,
                    "newcombe95_upper": hi2 - lo1,
                })
    return out


def summarize_h2o_trends(trajectory_rows: Sequence[dict]) -> List[dict]:
    """Fit a simple per-trajectory linear trend versus collision energy."""
    metrics = [
        "H2O_initial", "H2O_final", "H2O_minimum", "H2O_permanent_drop",
        "H2O_maximum_temporary_drop", "H2O_recovered_after_minimum"
    ]
    out: List[dict] = []
    x = [energy_value(str(r["energy"])) for r in trajectory_rows]
    if len(set(x)) < 2:
        return []
    xbar = statistics.fmean(x)
    sxx = sum((v - xbar) ** 2 for v in x)
    for metric in metrics:
        y = [float(r[metric]) for r in trajectory_rows]
        ybar = statistics.fmean(y)
        slope = sum((xi - xbar) * (yi - ybar) for xi, yi in zip(x, y)) / sxx if sxx else math.nan
        intercept = ybar - slope * xbar if not math.isnan(slope) else math.nan
        syy = sum((yi - ybar) ** 2 for yi in y)
        r_value = (
            sum((xi - xbar) * (yi - ybar) for xi, yi in zip(x, y)) / math.sqrt(sxx * syy)
            if sxx > 0 and syy > 0 else 0.0
        )
        out.append({
            "metric": metric,
            "n_trajectories": len(y),
            "slope_per_eV": slope,
            "intercept": intercept,
            "pearson_r": r_value,
            "minimum_energy_eV": min(x),
            "maximum_energy_eV": max(x),
        })
    return out

def write_report(
    outdir: Path,
    trajectory_rows: Sequence[dict],
    formula_branch: Sequence[dict],
    channel_branch: Sequence[dict],
    h2o_summary: Sequence[dict],
    expected_runs: int,
    tail_frames: int,
) -> None:
    by_energy: Dict[str, List[dict]] = defaultdict(list)
    for row in trajectory_rows:
        by_energy[row["energy"]].append(row)
    lines: List[str] = [
        "# Ensemble species analysis",
        "",
        f"This report summarizes all trajectories in each energy ensemble (target: {expected_runs} per energy).",
        f"One projectile-carbon outcome is assigned per trajectory using the modal formula/classification/location over the final {tail_frames} analyzed frames. Exact final-frame assignments remain in `trajectory_summary.csv`.",
        "",
    ]
    for energy in sorted(by_energy, key=energy_sort_key):
        rows = by_energy[energy]
        lines += [f"## {energy}", "", f"- Successfully summarized trajectories: **{len(rows)}**", ""]
        lines += ["### Projectile-carbon formula branching", "", "| Formula | Count | Fraction | Wilson 95% CI |", "|---|---:|---:|---:|"]
        for r in [x for x in formula_branch if x["energy"] == energy]:
            lines.append(
                f"| `{r['projectile_formula']}` | {r['count']} | {r['branching_fraction']:.4f} | "
                f"[{r['wilson95_lower']:.4f}, {r['wilson95_upper']:.4f}] |"
            )
        lines += ["", "### Formula + charge/radical-class branching", "", "| Channel | Count | Fraction | Wilson 95% CI |", "|---|---:|---:|---:|"]
        for r in [x for x in channel_branch if x["energy"] == energy]:
            lines.append(
                f"| `{r['projectile_channel']}` | {r['count']} | {r['branching_fraction']:.4f} | "
                f"[{r['wilson95_lower']:.4f}, {r['wilson95_upper']:.4f}] |"
            )
        lines += ["", "### H2O ensemble metrics", "", "| Metric | Mean ± SD | Median | Range | Runs > 0 |", "|---|---:|---:|---:|---:|"]
        for r in [x for x in h2o_summary if x["energy"] == energy]:
            lines.append(
                f"| `{r['metric']}` | {r['mean']:.4f} ± {r['sd']:.4f} | {r['median']:.4f} | "
                f"{r['minimum']:.4f}–{r['maximum']:.4f} | {r['runs_gt_zero']}/{r['n_trajectories']} |"
            )
        lines.append("")

    lines += [
        "## Interpretation",
        "",
        "- Branching fractions are trajectory counts divided by the number of successfully analyzed trajectories at that energy.",
        "- Wilson intervals quantify finite-sample uncertainty for the finite trajectory ensembles.",
        "- `H2O_permanent_drop` is initial minus final intact H2O. `H2O_maximum_temporary_drop` is initial minus the minimum intact-H2O count in the trajectory.",
        "- Formula labels are connectivity assignments from ReaxFF bond orders. Unusual formulas or ambiguous charge classes require structural inspection before chemical naming.",
        "- Each trajectory contributes one projectile outcome to the branching fractions.",
        "",
    ]
    (outdir / "ensemble_species_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize all trajectories for each collision energy")
    parser.add_argument("--version", action="version", version="%(prog)s 1.1")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--expected-runs", type=int, default=30)
    parser.add_argument("--projectile-id", type=int, default=3001)
    parser.add_argument("--tail-frames", type=int, default=5)
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Summarize the available runs, including a single energy")
    args = parser.parse_args()
    if args.expected_runs < 1:
        parser.error("--expected-runs must be >= 1")
    if args.tail_frames < 1:
        parser.error("--tail-frames must be >= 1")

    cases = read_manifest(args.manifest)
    validate_manifest(cases, args.expected_runs, args.allow_incomplete)
    args.outdir.mkdir(parents=True, exist_ok=True)

    trajectory_rows: List[dict] = []
    species_rows: List[dict] = []
    transition_rows: List[dict] = []
    errors: List[dict] = []

    for case in sorted(cases, key=lambda c: (energy_sort_key(c.energy), c.run)):
        try:
            trajectory, species, transitions = analyze_case(case, args.projectile_id, args.tail_frames)
            trajectory_rows.append(trajectory)
            species_rows.extend(species)
            transition_rows.extend(transitions)
            print(
                f"[OK] {case.energy} run {case.run:02d}: "
                f"{trajectory['projectile_stable_formula']} "
                f"({trajectory['projectile_stable_classification']}, {trajectory['projectile_stable_location']})"
            )
        except Exception as exc:  # continue to write a complete error manifest
            errors.append({"energy": case.energy, "run": case.run, "error": str(exc)})
            print(f"[ERROR] {case.energy} run {case.run:02d}: {exc}", file=sys.stderr)

    if errors:
        write_csv(args.outdir / "analysis_errors.csv", errors)
        raise SystemExit(f"Failed to analyze {len(errors)} trajectories; see {args.outdir / 'analysis_errors.csv'}")

    # Recheck the actual successful counts, not only the input manifest.
    success_counts = Counter(r["energy"] for r in trajectory_rows)
    if not args.allow_incomplete and any(n != args.expected_runs for n in success_counts.values()):
        raise SystemExit(f"Successful trajectory counts do not equal {args.expected_runs}: {dict(success_counts)}")

    trajectory_fields = list(dict.fromkeys(key for row in trajectory_rows for key in row))
    write_csv(args.outdir / "trajectory_summary.csv", trajectory_rows, trajectory_fields)
    write_csv(args.outdir / "projectile_transitions_all.csv", transition_rows)
    write_csv(args.outdir / "species_inventory_per_trajectory.csv", species_rows)

    formula_branch = summarize_branching(trajectory_rows, "projectile_stable_formula", "projectile_formula")
    class_branch = summarize_branching(trajectory_rows, "stable_channel_formula_class", "projectile_channel")
    outcome_branch = summarize_branching(
        trajectory_rows,
        "stable_outcome_formula_class_location",
        "projectile_outcome",
    )
    species_summary = summarize_species(species_rows)
    h2o_summary = summarize_h2o(trajectory_rows)
    h2o_trends = summarize_h2o_trends(trajectory_rows)

    write_csv(args.outdir / "projectile_formula_branching_by_energy.csv", formula_branch)
    write_csv(args.outdir / "projectile_channel_branching_by_energy.csv", class_branch)
    write_csv(args.outdir / "projectile_outcome_branching_by_energy.csv", outcome_branch)
    write_csv(args.outdir / "species_inventory_ensemble.csv", species_summary)
    write_csv(
        args.outdir / "carbon_species_inventory_ensemble.csv",
        [r for r in species_summary if int(r["carbon_containing"]) == 1],
        fieldnames=list(species_summary[0].keys()) if species_summary else [],
    )
    write_csv(args.outdir / "H2O_dissociation_ensemble.csv", h2o_summary)
    write_csv(args.outdir / "H2O_energy_trends.csv", h2o_trends,
              ("metric", "n_trajectories", "slope_per_eV", "intercept", "pearson_r",
               "minimum_energy_eV", "maximum_energy_eV"))

    formula_compare = compare_channels(formula_branch, "projectile_formula")
    channel_compare = compare_channels(class_branch, "projectile_channel")
    comparison_fields = (
        "energy_1", "count_1", "n_1", "fraction_1",
        "energy_2", "count_2", "n_2", "fraction_2",
        "fraction_difference_energy2_minus_energy1", "newcombe95_lower", "newcombe95_upper",
    )
    write_csv(args.outdir / "projectile_formula_energy_comparison.csv", formula_compare,
              ("projectile_formula", *comparison_fields))
    write_csv(args.outdir / "projectile_channel_energy_comparison.csv", channel_compare,
              ("projectile_channel", *comparison_fields))

    write_report(
        args.outdir,
        trajectory_rows,
        formula_branch,
        class_branch,
        h2o_summary,
        args.expected_runs,
        args.tail_frames,
    )

    print(f"\nWrote ensemble outputs to: {args.outdir}")
    for energy in sorted(success_counts, key=energy_sort_key):
        print(f"  {energy}: {success_counts[energy]} trajectories")
    print(f"Main report: {args.outdir / 'ensemble_species_report.md'}")


if __name__ == "__main__":
    main()
