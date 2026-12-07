#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstruct fragments and track surface chemistry in LAMMPS/ReaxFF trajectories."""

import argparse
import csv
import math
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from collections import defaultdict, Counter, deque
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from lunar_reference import LunarReference, cho_connectivity, qtext
from reaxff_frames import bond_frames, dump_frames, matched_frames, resolve_charges

__version__ = "1.2"

# Data structures

class ClusterType(Enum):
    NEUTRAL_MOLECULE = "neutral_molecule"
    CATION = "cation"
    ANION = "anion"
    RADICAL = "radical"
    AMBIGUOUS = "ambiguous"

@dataclass
class Atom:
    id: int
    element: str
    charge: float
    position: Tuple[float, float, float]
    coordination: int = 0
    bond_orders: Dict[int, float] = None
    charge_source: str = "trajectory"
    
    def __post_init__(self):
        if self.bond_orders is None:
            self.bond_orders = {}

@dataclass
class Cluster:
    atoms: List[Atom]
    cluster_id: int
    timestep: int
    total_charge: float = 0.0
    center_of_mass: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    classification: ClusterType = ClusterType.NEUTRAL_MOLECULE
    confidence: float = 0.0
    temporal_stability: float = 0.0
    validation_warnings: List[str] = None
    surface_analysis: Dict = None
    history_frames: int = 0
    instantaneous_classification: str = ""
    
    def __post_init__(self):
        self.total_charge = math.fsum(atom.charge for atom in self.atoms)
        self._calculate_center_of_mass()
        if self.validation_warnings is None:
            self.validation_warnings = []
        if self.surface_analysis is None:
            self.surface_analysis = {}
    
    def _calculate_center_of_mass(self):
        if not self.atoms:
            return
        x = sum(atom.position[0] for atom in self.atoms) / len(self.atoms)
        y = sum(atom.position[1] for atom in self.atoms) / len(self.atoms)
        z = sum(atom.position[2] for atom in self.atoms) / len(self.atoms)
        self.center_of_mass = (x, y, z)
    
    @property
    def molecular_formula(self) -> str:
        elem_counts = Counter(atom.element for atom in self.atoms)
        return "".join(f"{elem}{count if count > 1 else ''}" 
                      for elem, count in sorted(elem_counts.items()))
    
    @property
    def size(self) -> int:
        return len(self.atoms)

# Chemistry Constants

VALENCE_ELECTRONS = {
    "H": 1, "He": 2,
    "Li": 1, "Be": 2, "B": 3, "C": 4, "N": 5, "O": 6, "F": 7, "Ne": 8,
    "Na": 1, "Mg": 2, "Al": 3, "Si": 4, "P": 5, "S": 6, "Cl": 7, "Ar": 8,
}

TYPICAL_COORDINATION = {
    "H": 1, "C": 4, "N": 3, "O": 2, "F": 1,
    "Si": 4, "P": 3, "S": 2, "Cl": 1
}

# Utility Functions

def normalize_element(sym: str) -> str:
    s = sym.strip()
    if not s:
        return "X"
    return s[0].upper() + (s[1:].lower() if len(s) > 1 else "")

def mic_delta(d: float, L: float) -> float:
    if L <= 0:
        return d
    return d - round(d / L) * L

def distance_pbc(pos1: Tuple[float, float, float], 
                pos2: Tuple[float, float, float], 
                box: Tuple[float, float, float, float, float, float],
                periodic=(True, True, True)) -> float:
    xlo, xhi, ylo, yhi, zlo, zhi = box
    Lx, Ly, Lz = xhi - xlo, yhi - ylo, zhi - zlo
    
    dx = mic_delta(pos1[0] - pos2[0], Lx if periodic[0] else 0)
    dy = mic_delta(pos1[1] - pos2[1], Ly if periodic[1] else 0)
    dz = mic_delta(pos1[2] - pos2[2], Lz if periodic[2] else 0)
    
    return math.sqrt(dx*dx + dy*dy + dz*dz)

# Union-Find with Path Compression

class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n
        self.components = n
    
    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]
    
    def union(self, x: int, y: int) -> bool:
        root_x, root_y = self.find(x), self.find(y)
        
        if root_x == root_y:
            return False
        
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1
        
        self.components -= 1
        return True
    
    def get_components(self) -> Dict[int, List[int]]:
        components = defaultdict(list)
        for i in range(len(self.parent)):
            root = self.find(i)
            components[root].append(i)
        return dict(components)

# Temporal Classification

class EfficientTemporalClassifier:
    def __init__(self, 
                 window_size: int = 7,
                 stability_threshold: float = 0.7,
                 oscillation_penalty: float = 0.3):
        self.window_size = window_size
        self.stability_threshold = stability_threshold
        self.oscillation_penalty = oscillation_penalty
        
        self.timestep = None
        self.previous = {}
        self.current = {}
    
    def start_frame(self, timestep):
        if timestep != self.timestep:
            self.previous, self.current = self.current, {}
            self.timestep = timestep

    def get_cluster_signature(self, cluster):
        ids = tuple(sorted(atom.id for atom in cluster.atoms))
        edges = tuple(sorted((atom.id, j) for atom in cluster.atoms
                             for j in atom.bond_orders if atom.id < j))
        return ids, edges
    
    def update_and_classify(self, cluster, timestep: int) -> Dict[str, float]:
        self.start_frame(timestep)
        signature = self.get_cluster_signature(cluster)
        history = self.previous.get(signature)
        if history is None:
            history = deque(maxlen=self.window_size), deque(maxlen=self.window_size)
        classes, confidences = history
        classes.append(cluster.classification.value)
        confidences.append(cluster.confidence)
        self.current[signature] = history
        cluster.history_frames = len(classes)

        if len(classes) < 3:
            return {
                "final_classification": cluster.classification.value,
                "temporal_confidence": cluster.confidence,
                "stability_score": self._calculate_stability(list(classes)),
                "correction_applied": False
            }
        
        recent_classifications = list(classes)
        recent_confidences = list(confidences)
        
        stability_score = self._calculate_stability(recent_classifications)
        oscillation_detected = self._detect_oscillation(recent_classifications)
        
        if stability_score > self.stability_threshold:
            most_common_class = Counter(recent_classifications).most_common(1)[0][0]
            boosted_confidence = min(1.0, 
                np.mean(recent_confidences) * (1 + stability_score * 0.2))
            
            return {
                "final_classification": most_common_class,
                "temporal_confidence": boosted_confidence,
                "stability_score": stability_score,
                "correction_applied": most_common_class != cluster.classification.value
            }
        
        elif oscillation_detected:
            most_common_class = Counter(recent_classifications).most_common(1)[0][0]
            penalized_confidence = max(0.1, 
                np.mean(recent_confidences) * (1 - self.oscillation_penalty))
            
            return {
                "final_classification": most_common_class,
                "temporal_confidence": penalized_confidence,
                "stability_score": stability_score,
                "correction_applied": True,
                "oscillation_detected": True
            }
        
        else:
            return {
                "final_classification": cluster.classification.value,
                "temporal_confidence": cluster.confidence * 0.9,
                "stability_score": stability_score,
                "correction_applied": False
            }
    
    def _calculate_stability(self, classifications: List[str]) -> float:
        if len(classifications) <= 1:
            return 1.0
        
        most_common_count = Counter(classifications).most_common(1)[0][1]
        return most_common_count / len(classifications)
    
    def _detect_oscillation(self, classifications: List[str]) -> bool:
        if len(classifications) < 4:
            return False
        
        unique_classes = set(classifications)
        
        if len(unique_classes) <= 1:
            return False
        
        if len(unique_classes) == 2:
            last_4 = classifications[-4:]
            if len(set([last_4[0], last_4[2]])) == 1 and len(set([last_4[1], last_4[3]])) == 1:
                if last_4[0] != last_4[1]:
                    return True
        
        return False

# Fast Physics Validator

class FastPhysicsValidator:
    def __init__(self):
        self.stable_neutrals = {
            'H2O', 'CO2', 'CH4', 'NH3', 'N2', 'O2', 'H2', 'CO', 'NO', 'SO2',
            'H2S', 'C2H2', 'C2H4', 'C2H6', 'CH3OH', 'HCHO'
        }
    
    def quick_validate(self, cluster, temporal_result: Dict) -> Dict:
        validation_score = 1.0
        warnings = []
        
        formula = cluster.molecular_formula
        if abs(cluster.total_charge) < 0.3 and formula in self.stable_neutrals:
            if temporal_result["final_classification"] != "neutral_molecule":
                warnings.append(f"Known stable molecule {formula} classified as {temporal_result['final_classification']}")
                validation_score *= 0.8
        
        if cluster.size == 1:
            if abs(cluster.total_charge) < 0.3:
                if temporal_result["final_classification"] != "radical":
                    warnings.append("Single atom with no charge should likely be radical")
                    validation_score *= 0.7
        
        max_reasonable_charge = cluster.size * 2
        if abs(cluster.total_charge) > max_reasonable_charge:
            warnings.append(f"Unreasonably high charge {cluster.total_charge:.2f} for {cluster.size} atoms")
            validation_score *= 0.5
        
        return {
            **temporal_result,
            "validation_score": validation_score,
            "warnings": warnings,
            "validated": len(warnings) == 0
        }

# Density-Based Surface Analyzer

class DensityBasedSurfaceAnalyzer:
    def __init__(self, 
                 monolayer_thickness: float = 3.5,
                 surface_layers: int = 4,
                 density_bins: int = 100,
                 interface_threshold: float = 0.3):
        
        self.monolayer_thickness = monolayer_thickness
        self.surface_layers = surface_layers
        self.surface_thickness = surface_layers * monolayer_thickness
        self.density_bins = density_bins
        self.interface_threshold = interface_threshold
        
        self.detected_interfaces = []
        self.topmost_surface_z = None
        self.bottommost_surface_z = None
        self.density_profile_data = None
    
    def detect_interfaces(self, atoms_data: List[Dict]) -> Dict:
        z_coords = [atom['position'][2] for atom in atoms_data]
        z_min, z_max = min(z_coords), max(z_coords)
        
        bins = np.linspace(z_min - 2, z_max + 2, self.density_bins)
        density, bin_edges = np.histogram(z_coords, bins=bins, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # Simple smoothing without scipy
        smooth_density = np.convolve(density, np.ones(3)/3, mode='same')
        
        bulk_density = np.max(smooth_density)
        threshold_density = self.interface_threshold * bulk_density
        
        # Find interface positions
        interfaces = []
        for i in range(1, len(smooth_density)):
            if (smooth_density[i-1] >= threshold_density and 
                smooth_density[i] < threshold_density):
                interfaces.append(bin_centers[i])
        
        self.topmost_surface_z = max(z_coords)
        self.bottommost_surface_z = min(z_coords)
        self.detected_interfaces = interfaces if interfaces else [self.topmost_surface_z]
        
        self.density_profile_data = {
            'bin_centers': bin_centers,
            'raw_density': density,
            'smooth_density': smooth_density,
            'threshold_density': threshold_density,
            'bulk_density': bulk_density,
            'material_z_range': (z_min, z_max)
        }
        
        return {
            'interfaces': self.detected_interfaces,
            'topmost_surface': self.topmost_surface_z,
            'bottommost_surface': self.bottommost_surface_z,
            'bulk_density': bulk_density,
            'material_z_range': (z_min, z_max),
            'n_interfaces': len(self.detected_interfaces)
        }
    
    def analyze_cluster_location(self, cluster) -> Dict:
        z_coords = [atom.position[2] for atom in cluster.atoms]
        cluster_z_min = min(z_coords)
        cluster_z_max = max(z_coords)
        cluster_z_center = np.mean(z_coords)
        cluster_z_span = cluster_z_max - cluster_z_min
        
        distance_from_top = self.topmost_surface_z - cluster_z_center
        distance_from_bottom = cluster_z_center - self.bottommost_surface_z
        
        surface_atoms = 0
        bulk_atoms = 0
        
        for z in z_coords:
            near_interface = False
            for interface_z in self.detected_interfaces:
                if abs(z - interface_z) <= self.surface_thickness / 2:
                    near_interface = True
                    break
            
            if near_interface:
                surface_atoms += 1
            else:
                bulk_atoms += 1
        
        surface_fraction = surface_atoms / len(z_coords)
        
        if surface_fraction >= 0.7:
            location = "surface"
        elif surface_fraction <= 0.3:
            location = "bulk"
        else:
            location = "interface"
        
        monolayers_from_top = distance_from_top / self.monolayer_thickness
        in_reactive_layer = distance_from_top >= 0 and distance_from_top <= self.surface_thickness
        
        return {
            "location": location,
            "surface_fraction": surface_fraction,
            "z_center": cluster_z_center,
            "z_min": cluster_z_min,
            "z_max": cluster_z_max,
            "z_span": cluster_z_span,
            "distance_from_top_surface": distance_from_top,
            "distance_from_bottom_surface": distance_from_bottom,
            "monolayers_from_top": monolayers_from_top,
            "in_reactive_surface_layer": in_reactive_layer,
            "surface_atoms": surface_atoms,
            "bulk_atoms": bulk_atoms
        }

# Fragment classification

class ClusterClassifier:
    def __init__(self, 
                 charge_threshold: float = 0.3,
                 coordination_tolerance: float = 0.3):
        self.charge_threshold = charge_threshold
        self.coordination_tolerance = coordination_tolerance
    
    def classify_cluster(self, cluster: Cluster) -> Dict[str, float]:
        scores = {
            ClusterType.NEUTRAL_MOLECULE: 0.0,
            ClusterType.CATION: 0.0,
            ClusterType.ANION: 0.0,
            ClusterType.RADICAL: 0.0
        }
        
        # Criterion 1: Net charge analysis
        charge_scores = self._analyze_net_charge(cluster)
        for k, v in charge_scores.items():
            scores[k] += v
        
        # Criterion 2: Electron balance analysis
        electron_scores = self._analyze_electron_balance(cluster)
        for k, v in electron_scores.items():
            scores[k] += v
        
        # Criterion 3: Coordination environment
        coord_scores = self._analyze_coordination(cluster)
        for k, v in coord_scores.items():
            scores[k] += v
        
        # Criterion 4: Chemical reasonableness
        chem_scores = self._analyze_chemical_reasonableness(cluster)
        for k, v in chem_scores.items():
            scores[k] += v
        
        return self._make_classification_decision(scores, cluster)
    
    def _analyze_net_charge(self, cluster: Cluster) -> Dict[ClusterType, float]:
        total_charge = abs(cluster.total_charge)
        
        if total_charge < self.charge_threshold:
            return {
                ClusterType.NEUTRAL_MOLECULE: 0.4,
                ClusterType.RADICAL: 0.1
            }
        elif cluster.total_charge > 0:
            confidence = min(1.0, total_charge)
            return {ClusterType.CATION: confidence * 0.6}
        else:
            confidence = min(1.0, total_charge)
            return {ClusterType.ANION: confidence * 0.6}
    
    def _analyze_electron_balance(self, cluster: Cluster) -> Dict[ClusterType, float]:
        total_valence = sum(VALENCE_ELECTRONS.get(atom.element, 0) for atom in cluster.atoms)
        charge_int = int(round(cluster.total_charge))
        expected_electrons = total_valence - charge_int
        
        if expected_electrons % 2 == 1:
            return {ClusterType.RADICAL: 0.3}
        else:
            return {ClusterType.NEUTRAL_MOLECULE: 0.2}
    
    def _analyze_coordination(self, cluster: Cluster) -> Dict[ClusterType, float]:
        unusual_coordination = 0
        
        for atom in cluster.atoms:
            expected = TYPICAL_COORDINATION.get(atom.element, 2)
            actual = atom.coordination
            
            if actual > 0:
                deviation = abs(actual - expected) / expected
                if deviation > self.coordination_tolerance:
                    unusual_coordination += deviation
        
        if unusual_coordination > 0:
            return {
                ClusterType.RADICAL: 0.2,
                ClusterType.CATION: 0.1,
                ClusterType.ANION: 0.1
            }
        
        return {ClusterType.NEUTRAL_MOLECULE: 0.15}
    
    def _analyze_chemical_reasonableness(self, cluster: Cluster) -> Dict[ClusterType, float]:
        formula = cluster.molecular_formula
        
        stable_molecules = {
            "H2O", "CO2", "CH4", "NH3", "N2", "O2", "H2", "CO", "NO", "OH"
        }
        
        if formula in stable_molecules:
            if abs(cluster.total_charge) < 0.3:
                return {ClusterType.NEUTRAL_MOLECULE: 0.3}
        
        if cluster.size == 1:
            if abs(cluster.total_charge) > 0.5:
                if cluster.total_charge > 0:
                    return {ClusterType.CATION: 0.4}
                else:
                    return {ClusterType.ANION: 0.4}
            else:
                return {ClusterType.RADICAL: 0.3}
        
        return {ClusterType.NEUTRAL_MOLECULE: 0.05}
    
    def _make_classification_decision(self, scores: Dict[ClusterType, float], 
                                    cluster: Cluster) -> Dict[str, float]:
        total_score = sum(scores.values())
        if total_score == 0:
            scores[ClusterType.NEUTRAL_MOLECULE] = 1.0
            total_score = 1.0
        
        normalized_scores = {k: v / total_score for k, v in scores.items()}
        
        primary_type = max(normalized_scores, key=normalized_scores.get)
        confidence = normalized_scores[primary_type]
        
        sorted_scores = sorted(normalized_scores.items(), 
                             key=lambda x: x[1], reverse=True)
        
        is_ambiguous = (len(sorted_scores) > 1 and 
                       sorted_scores[1][1] > 0.3 and 
                       abs(sorted_scores[0][1] - sorted_scores[1][1]) < 0.2)
        
        cluster.classification = primary_type if not is_ambiguous else ClusterType.AMBIGUOUS
        cluster.confidence = confidence
        
        return {
            "primary_type": primary_type.value,
            "confidence": confidence,
            "is_ambiguous": is_ambiguous
        }

class EnhancedEfficientClassifier(ClusterClassifier):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.temporal_classifier = EfficientTemporalClassifier()
        self.physics_validator = FastPhysicsValidator()
        self.processing_stats = {
            'total_clusters': 0,
            'corrections_applied': 0,
            'oscillations_detected': 0,
            'warnings_raised': 0
        }
    
    def classify_with_temporal_validation(self, cluster, timestep: int) -> Dict:
        self.temporal_classifier.start_frame(timestep)
        if not math.isfinite(cluster.total_charge):
            cluster.classification = ClusterType.AMBIGUOUS
            cluster.instantaneous_classification = cluster.classification.value
            cluster.validation_warnings = ["Missing ReaxFF charge for one or more atoms"]
            self.processing_stats['total_clusters'] += 1
            self.processing_stats['warnings_raised'] += 1
            return {"final_classification": "ambiguous", "validated": False,
                    "warnings": cluster.validation_warnings}
        self.classify_cluster(cluster)
        cluster.instantaneous_classification = cluster.classification.value
        temporal_result = self.temporal_classifier.update_and_classify(cluster, timestep)
        final_result = self.physics_validator.quick_validate(cluster, temporal_result)
        
        self.processing_stats['total_clusters'] += 1
        if temporal_result.get('correction_applied', False):
            self.processing_stats['corrections_applied'] += 1
        if temporal_result.get('oscillation_detected', False):
            self.processing_stats['oscillations_detected'] += 1
        if not final_result.get('validated', True):
            self.processing_stats['warnings_raised'] += 1
        
        cluster.classification = ClusterType(final_result['final_classification'])
        cluster.confidence = final_result['temporal_confidence']
        cluster.temporal_stability = final_result['stability_score']
        cluster.validation_warnings = final_result['warnings']
        
        return final_result
    
    def get_processing_summary(self) -> Dict:
        stats = self.processing_stats.copy()
        if stats['total_clusters'] > 0:
            stats['correction_rate'] = stats['corrections_applied'] / stats['total_clusters']
            stats['oscillation_rate'] = stats['oscillations_detected'] / stats['total_clusters']
            stats['warning_rate'] = stats['warnings_raised'] / stats['total_clusters']
        
        return stats

# I/O Functions

def parse_type_map(path: str) -> Dict[int, str]:
    type_to_element = {}
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or row[0].strip().lower() in ("type", "atom_type"):
                continue
            try:
                atom_type = int(row[0])
                element = normalize_element(row[1])
                type_to_element[atom_type] = element
            except (ValueError, IndexError):
                continue
    
    if not type_to_element:
        raise ValueError("Empty type map. Provide CSV with 'type,element' format.")
    
    return type_to_element

def parse_lammpstrj(path: str, stride: int = 1):
    """Compatibility iterator for callers using (step, bounds, atoms)."""
    for frame in dump_frames(path, stride):
        yield frame.step, frame.box, frame.atoms


def parse_bonds_file(path: str) -> Dict[int, Dict[int, List[Tuple[int, float]]]]:
    if not path or not os.path.exists(path):
        return {}
    return {frame.step: frame.neighbors for frame in bond_frames(path)}

# Fragment reconstruction

class EnhancedClusterBuilder:
    def __init__(self, 
                 type_to_element: Dict[int, str],
                 default_bond_threshold: float = 0.30,
                 pair_thresholds: Dict[Tuple[str, str], float] = None,
                 max_coordination: Dict[str, int] = None,
                 distance_caps: Dict[Tuple[str, str], float] = None,
                 **surface_kwargs):
        
        self.type_to_element = type_to_element
        self.default_threshold = default_bond_threshold
        self.pair_thresholds = pair_thresholds or {}
        self.max_coordination = max_coordination or {}
        self.distance_caps = distance_caps or {}
        
        self.classifier = EnhancedEfficientClassifier()
        
        # Surface analyzer
        self.surface_analyzer = DensityBasedSurfaceAnalyzer(**surface_kwargs)
        self.interface_data = None
    
    def build_clusters(self, 
                      timestep: int, 
                      box: Tuple[float, float, float, float, float, float],
                      atoms_data: List[Dict],
                      bonds_data: Dict[int, List[Tuple[int, float]]] = None,
                      periodic=(True, True, True)) -> List[Cluster]:
        
        n_atoms = len(atoms_data)
        self.classifier.temporal_classifier.start_frame(timestep)
        if n_atoms == 0:
            return []
        
        # Detect interfaces for first frame or periodically
        if self.interface_data is None or timestep % 10000 == 0:
            print(f"Detecting interfaces at timestep {timestep}...")
            self.interface_data = self.surface_analyzer.detect_interfaces(atoms_data)
            print(f"Topmost surface at z = {self.interface_data['topmost_surface']:.2f} A")
        
        # Create atom objects
        atoms = []
        id_to_index = {}
        
        for i, atom_data in enumerate(atoms_data):
            element = self.type_to_element.get(atom_data["type"], "X")
            atom = Atom(
                id=atom_data["id"],
                element=element,
                charge=atom_data["charge"],
                charge_source=atom_data.get("charge_source", "trajectory"),
                position=atom_data["position"]
            )
            atoms.append(atom)
            id_to_index[atom_data["id"]] = i
        
        # Merge directional entries, then apply the same accepted edges to
        # fragment membership, coordination, and the Gasteiger calculation.
        uf = UnionFind(n_atoms)
        candidates = {}
        for atom_id, neighbors in (bonds_data or {}).items():
            for other, order in neighbors:
                if atom_id != other and atom_id in id_to_index and other in id_to_index:
                    key = (min(atom_id, other), max(atom_id, other))
                    candidates[key] = max(order, candidates.get(key, -math.inf))
        for (first, second), bond_order in sorted(candidates.items(), key=lambda item: (-item[1], item[0])):
            i, j = id_to_index[first], id_to_index[second]
            elem_i, elem_j = atoms[i].element, atoms[j].element
            # Check bond order threshold
            threshold = self.pair_thresholds.get((elem_i, elem_j), 
                        self.pair_thresholds.get((elem_j, elem_i), self.default_threshold))
            
            if bond_order < threshold:
                continue
            
            # Check distance cap if specified
            distance_cap = self.distance_caps.get((elem_i, elem_j),
                          self.distance_caps.get((elem_j, elem_i), float('inf')))
            
            if distance_cap < float('inf'):
                distance = distance_pbc(atoms[i].position, atoms[j].position, box, periodic)
                if distance > distance_cap:
                    continue
            
            # Check maximum coordination constraints
            max_coord_i = self.max_coordination.get(elem_i, 20)
            max_coord_j = self.max_coordination.get(elem_j, 20)
            
            if atoms[i].coordination >= max_coord_i or atoms[j].coordination >= max_coord_j:
                continue
            
            # Form bond
            uf.union(i, j)
            atoms[i].bond_orders[second] = bond_order
            atoms[j].bond_orders[first] = bond_order
            atoms[i].coordination += 1
            atoms[j].coordination += 1
        
        # Create clusters from connected components
        components = uf.get_components()
        clusters = []
        
        for cluster_id, atom_indices in enumerate(components.values()):
            cluster_atoms = [atoms[i] for i in atom_indices]
            cluster = Cluster(
                atoms=cluster_atoms,
                cluster_id=cluster_id + 1,
                timestep=timestep
            )
            
            # Classify the cluster with temporal validation
            self.classifier.classify_with_temporal_validation(cluster, timestep)
            
            # Add surface analysis
            surface_analysis = self.surface_analyzer.analyze_cluster_location(cluster)
            cluster.surface_analysis = surface_analysis
            
            clusters.append(cluster)
        
        # Sort by size and smallest atom ID for reproducible output
        clusters.sort(key=lambda c: (-c.size, min(atom.id for atom in c.atoms)))
        
        return clusters
    
    def get_classifier_stats(self):
        return self.classifier.get_processing_summary()

# Output Functions

SURFACE_FIELDS = [
    "timestep", "cluster_id", "size", "molecular_formula", "total_charge",
    "classification", "confidence", "temporal_stability", 
    "location", "surface_fraction", "z_center", "z_min", "z_max", "z_span",
    "distance_from_top_surface", "monolayers_from_top", 
    "in_reactive_surface_layer", "surface_atoms", "bulk_atoms",
    "atom_ids", "elements", "charges", "warnings", "charge_sources", "history_frames",
    "instantaneous_classification", "cho_connectivity"
]


def surface_row(cluster):
    sa = cluster.surface_analysis
    return {
        "timestep": cluster.timestep,
        "cluster_id": cluster.cluster_id,
        "size": cluster.size,
        "molecular_formula": cluster.molecular_formula,
        "total_charge": qtext(cluster.total_charge),
        "classification": cluster.classification.value,
        "confidence": f"{cluster.confidence:.3f}",
        "temporal_stability": f"{cluster.temporal_stability:.3f}",
        "location": sa.get("location", "unknown"),
        "surface_fraction": f"{sa.get('surface_fraction', 0):.3f}",
        "z_center": f"{sa.get('z_center', 0):.3f}",
        "z_min": f"{sa.get('z_min', 0):.3f}",
        "z_max": f"{sa.get('z_max', 0):.3f}",
        "z_span": f"{sa.get('z_span', 0):.3f}",
        "distance_from_top_surface": f"{sa.get('distance_from_top_surface', 0):.3f}",
        "monolayers_from_top": f"{sa.get('monolayers_from_top', 0):.2f}",
        "in_reactive_surface_layer": sa.get("in_reactive_surface_layer", False),
        "surface_atoms": sa.get("surface_atoms", 0),
        "bulk_atoms": sa.get("bulk_atoms", 0),
        "atom_ids": ";".join(str(atom.id) for atom in cluster.atoms),
        "elements": ";".join(atom.element for atom in cluster.atoms),
        "charges": ";".join(qtext(atom.charge) for atom in cluster.atoms),
        "charge_sources": ";".join(atom.charge_source for atom in cluster.atoms),
        "history_frames": cluster.history_frames,
        "instantaneous_classification": cluster.instantaneous_classification,
        "cho_connectivity": cho_connectivity(cluster.atoms),
        "warnings": ";".join(cluster.validation_warnings) if cluster.validation_warnings else ""
    }


def write_comprehensive_results(clusters, output_prefix):
    path = f"{output_prefix}_surface_analysis.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SURFACE_FIELDS)
        writer.writeheader()
        writer.writerows(surface_row(c) for c in clusters)
    return path


def write_interface_summary(interface_data: Dict, surface_analyzer, output_prefix: str):
    """Write interface detection summary with topmost surface info"""
    summary_file = f"{output_prefix}_interface_summary.txt"
    
    with open(summary_file, 'w') as f:
        f.write("INTERFACE DETECTION SUMMARY\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"TOPMOST SURFACE POSITION: {interface_data['topmost_surface']:.3f} A\n")
        f.write(f"BOTTOMMOST SURFACE POSITION: {interface_data['bottommost_surface']:.3f} A\n")
        f.write(f"TOTAL MATERIAL HEIGHT: {interface_data['topmost_surface'] - interface_data['bottommost_surface']:.3f} A\n\n")
        
        f.write(f"Detection Parameters:\n")
        f.write(f"  Density bins: {surface_analyzer.density_bins}\n")
        f.write(f"  Interface threshold: {surface_analyzer.interface_threshold:.1%} of bulk density\n")
        f.write(f"  Surface layer thickness: {surface_analyzer.surface_thickness:.1f} A\n")
        f.write(f"  Monolayer thickness: {surface_analyzer.monolayer_thickness:.1f} A\n\n")
        
        f.write(f"Detected Interfaces ({len(interface_data['interfaces'])}):\n")
        for i, pos in enumerate(interface_data['interfaces'], 1):
            f.write(f"  Interface {i}: {pos:.3f} A\n")
        
        f.write(f"\nMaterial Properties:\n")
        f.write(f"  Bulk density: {interface_data['bulk_density']:.6f} atoms/A^3\n")
        f.write(f"  Material z-range: {interface_data['material_z_range'][0]:.3f} to {interface_data['material_z_range'][1]:.3f} A\n")
    
    return summary_file

EVOLUTION_FIELDS = ["timestep", "species", "surface_count", "bulk_count",
                    "interface_count", "total_count"]
BALANCE_FIELDS = ["timestep", "n_atoms", "n_q_trajectory", "n_q_bonds", "n_q_missing",
                  "n_q_in_both", "sum_reaxff_q_e", "max_abs_dump_bonds_delta_e"]
REFERENCE_FIELDS = ["timestep", "cluster_id", "molecular_formula", "cho_connectivity",
                    "atom_id", "element", "charge_source", "q_reaxff_e", "fragment_q_reaxff_e",
                    "reference_status", "hybridization", "q_gasteiger_neutral_e",
                    "centered_delta_e", "fragment_centered_rms_e"]


def evolution_rows(clusters, timestep):
    counts = defaultdict(Counter)
    for cluster in clusters:
        species = f"{cluster.molecular_formula}_{cluster.classification.value}"
        location = cluster.surface_analysis.get("location", "interface")
        counts[species][location] += 1
    for species, locations in sorted(counts.items()):
        yield {"timestep": timestep, "species": species, "surface_count": locations["surface"],
               "bulk_count": locations["bulk"], "interface_count": locations["interface"],
               "total_count": sum(locations.values())}


def analyze_surface_chemistry_evolution(all_clusters, output_prefix):
    by_time = defaultdict(list)
    for cluster in all_clusters:
        by_time[cluster.timestep].append(cluster)
    path = f"{output_prefix}_surface_evolution.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVOLUTION_FIELDS)
        writer.writeheader()
        for timestep, clusters in sorted(by_time.items()):
            writer.writerows(evolution_rows(clusters, timestep))
    return path


def analyze_trajectory(args, builder, reference):
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    fields = {"surface_analysis": SURFACE_FIELDS, "surface_evolution": EVOLUTION_FIELDS,
              "charge_balance": BALANCE_FIELDS}
    if reference is not None:
        fields["charge_comparison"] = REFERENCE_FIELDS
    extractor = None
    rescorer = None
    if getattr(args, "ml_features", False) or getattr(args, "ml_model", None):
        from ml_features import FEATURE_FIELDS, FragmentFeatures
        extractor = FragmentFeatures(args.trajectory_id)
        fields["ml_features"] = FEATURE_FIELDS
        if getattr(args, "ml_model", None):
            from ml_rescore import Rescorer
            rescorer = Rescorer(args.ml_model)
    classification_counts = Counter()
    location_counts = Counter()
    frame_count = 0
    compared_fragments = 0
    # Process one frame at a time. Only publish outputs after the full input succeeds.
    with TemporaryDirectory(dir=prefix.parent) as scratch:
        staged = Path(scratch) / prefix.name
        with ExitStack() as stack:
            writers = {}
            for suffix, names in fields.items():
                handle = stack.enter_context(open(f"{staged}_{suffix}.csv", "w", newline=""))
                writers[suffix] = csv.DictWriter(handle, fieldnames=names)
                writers[suffix].writeheader()
            for frame, bonds in matched_frames(args.lammpstrj, args.bonds, args.stride):
                if frame.tilted and builder.distance_caps:
                    raise ValueError("Distance caps require an orthorhombic cell")
                writers["charge_balance"].writerow(resolve_charges(frame, bonds))
                clusters = builder.build_clusters(frame.step, frame.box, frame.atoms,
                                                  bonds.neighbors, frame.periodic)
                writers["surface_analysis"].writerows(surface_row(c) for c in clusters)
                writers["surface_evolution"].writerows(evolution_rows(clusters, frame.step))
                if extractor is not None:
                    writers["ml_features"].writerows(extractor.rows(frame, clusters))
                for c in clusters:
                    classification_counts[c.classification.value] += 1
                    location_counts[c.surface_analysis.get("location", "unknown")] += 1
                if reference is not None:
                    for c in clusters:
                        if args.charge_atom_id is None or any(a.id == args.charge_atom_id for a in c.atoms):
                            compared_fragments += 1
                            writers["charge_comparison"].writerows(reference.rows(c, frame))
                frame_count += 1
        if frame_count == 0:
            raise ValueError("No trajectory frames were analyzed")
        if reference is not None and args.charge_atom_id is not None and not compared_fragments:
            raise ValueError(f"Requested atom ID {args.charge_atom_id} was absent from all analyzed frames")
        if rescorer is not None:
            rescorer.write_predictions([Path(f"{staged}_ml_features.csv")], Path(f"{staged}_ml_predictions.csv"))
        if builder.interface_data:
            write_interface_summary(builder.interface_data, builder.surface_analyzer, staged)
        for path in Path(scratch).iterdir():
            os.replace(path, prefix.parent / path.name)
    return frame_count, classification_counts, location_counts


# Main Function

def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct ice fragments from ReaxFF bond orders and compare their atomic charges."
    )
    
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    parser.add_argument("--lammpstrj", required=True, help="LAMMPS trajectory file")
    parser.add_argument("--bonds", required=True, help="ReaxFF bonds file")
    parser.add_argument("--type-map", required=True, help="CSV file mapping atom types to elements")
    parser.add_argument("--output-prefix", default="analysis", help="Prefix for output files")
    parser.add_argument("--stride", type=int, default=1, help="Process every nth frame")
    parser.add_argument("--bond-threshold", type=float, default=0.30, help="Default bond order threshold")
    parser.add_argument("--pair-thresholds", action="append", default=[], help="Element pair thresholds, e.g., 'C-O=0.70'")
    parser.add_argument("--max-coordination", action="append", default=[], help="Max coordination per element, e.g., 'H:1'")
    parser.add_argument("--distance-caps", action="append", default=[], help="Distance caps for pairs, e.g., 'C-O=1.70'")
    
    parser.add_argument("--lunar-dir", metavar="DIR",
                        help="LUNAR checkout for a per-atom neutral Gasteiger comparison")
    parser.add_argument("--charge-atom-id", type=int, metavar="ID",
                        help="Write the comparison only for the fragment containing this atom")
    parser.add_argument("--ml-features", action="store_true",
                        help="Export fragment descriptors for supervised charge or radical review")
    parser.add_argument("--trajectory-id", help="Unique physical trajectory ID for matching reference labels")
    parser.add_argument("--ml-model", type=Path, metavar="MODEL",
                        help="Export descriptors and audit labels with a trained reaxff-ml model")

    # Surface analysis parameters
    parser.add_argument("--monolayer-thickness", type=float, default=3.5, help="Monolayer thickness in A (default: 3.5)")
    parser.add_argument("--surface-layers", type=int, default=4, help="Number of surface layers (default: 4)")
    parser.add_argument("--density-bins", type=int, default=100, help="Density profile resolution (default: 100)")
    parser.add_argument("--interface-threshold", type=float, default=0.3, help="Interface detection threshold (default: 0.3)")
    
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    if args.charge_atom_id is not None and not args.lunar_dir:
        parser.error("--charge-atom-id requires --lunar-dir")
    if (args.ml_features or args.ml_model) and not (args.trajectory_id or "").strip():
        parser.error("--ml-features and --ml-model require a nonempty --trajectory-id")
    reference = LunarReference(args.lunar_dir) if args.lunar_dir else None
    
    print("Reading the atom type map and bond-order settings...")
    type_to_element = parse_type_map(args.type_map)
    
    # Parse pair thresholds
    pair_thresholds = {}
    for threshold_spec in args.pair_thresholds:
        if "=" in threshold_spec and "-" in threshold_spec:
            pair, value = threshold_spec.split("=")
            elem1, elem2 = pair.split("-")
            elem1, elem2 = normalize_element(elem1), normalize_element(elem2)
            threshold = float(value)
            pair_thresholds[(elem1, elem2)] = threshold
            pair_thresholds[(elem2, elem1)] = threshold
    
    # Parse max coordination
    max_coordination = {}
    for coord_spec in args.max_coordination:
        if ":" in coord_spec:
            elem, max_coord = coord_spec.split(":")
            max_coordination[normalize_element(elem)] = int(max_coord)
    
    # Parse distance caps
    distance_caps = {}
    for cap_spec in args.distance_caps:
        if "=" in cap_spec and "-" in cap_spec:
            pair, value = cap_spec.split("=")
            elem1, elem2 = pair.split("-")
            elem1, elem2 = normalize_element(elem1), normalize_element(elem2)
            cap = float(value)
            distance_caps[(elem1, elem2)] = cap
            distance_caps[(elem2, elem1)] = cap
    
    cluster_builder = EnhancedClusterBuilder(
        type_to_element=type_to_element,
        default_bond_threshold=args.bond_threshold,
        pair_thresholds=pair_thresholds,
        max_coordination=max_coordination,
        distance_caps=distance_caps,
        monolayer_thickness=args.monolayer_thickness,
        surface_layers=args.surface_layers,
        density_bins=args.density_bins,
        interface_threshold=args.interface_threshold
    )
    
    try:
        timestep_count, classification_counts, location_counts = analyze_trajectory(args, cluster_builder, reference)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    total_clusters = sum(classification_counts.values())
    surface_file = f"{args.output_prefix}_surface_analysis.csv"
    evolution_file = f"{args.output_prefix}_surface_evolution.csv"
    if cluster_builder.interface_data:
        summary_file = f"{args.output_prefix}_interface_summary.txt"

    # Get processing statistics
    stats = cluster_builder.get_classifier_stats()
    
    print("\nAnalysis complete.")
    print(f"Total timesteps processed: {timestep_count}")
    print(f"Total clusters found: {total_clusters}")
    
    # Classification statistics
    print(f"\nClassification Distribution:")
    for classification, count in classification_counts.most_common():
        percentage = (count / total_clusters) * 100
        print(f"  {classification}: {count} ({percentage:.1f}%)")
    
    print(f"\nSurface Location Distribution:")
    for location, count in location_counts.most_common():
        percentage = (count / total_clusters) * 100
        print(f"  {location}: {count} ({percentage:.1f}%)")
    
    # Temporal validation statistics
    print(f"\nTemporal Validation Statistics:")
    print(f"  Corrections applied: {stats['corrections_applied']} ({stats.get('correction_rate', 0)*100:.1f}%)")
    print(f"  Oscillations detected: {stats['oscillations_detected']} ({stats.get('oscillation_rate', 0)*100:.1f}%)")
    print(f"  Warnings raised: {stats['warnings_raised']} ({stats.get('warning_rate', 0)*100:.1f}%)")
    
    # Interface information
    if cluster_builder.interface_data:
        print(f"\nSurface Detection Results:")
        print(f"  Topmost surface: {cluster_builder.interface_data['topmost_surface']:.2f} A")
        print(f"  Bottommost surface: {cluster_builder.interface_data['bottommost_surface']:.2f} A")
        print(f"  Material height: {cluster_builder.interface_data['topmost_surface'] - cluster_builder.interface_data['bottommost_surface']:.2f} A")
    
    print(f"\nOutput files generated:")
    print(f"  - {surface_file} (per-fragment classifications and coordinates)")
    print(f"  - {evolution_file} (surface vs bulk chemistry evolution)")
    print(f"  - {args.output_prefix}_charge_balance.csv")
    if reference is not None:
        print(f"  - {args.output_prefix}_charge_comparison.csv")
    if args.ml_features or args.ml_model:
        print(f"  - {args.output_prefix}_ml_features.csv")
    if args.ml_model:
        print(f"  - {args.output_prefix}_ml_predictions.csv")
    if 'summary_file' in locals():
        print(f"  - {summary_file} (interface summary with topmost surface)")
    
if __name__ == "__main__":
    main()
