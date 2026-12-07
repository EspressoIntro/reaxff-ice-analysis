#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconstruct fragments and track surface chemistry in LAMMPS/ReaxFF trajectories."""

import argparse
import csv
import math
import os
from pathlib import Path
import numpy as np
from collections import defaultdict, Counter, deque
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

__version__ = "1.0"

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
    
    def __post_init__(self):
        self.total_charge = sum(atom.charge for atom in self.atoms)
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
                box: Tuple[float, float, float, float, float, float]) -> float:
    xlo, xhi, ylo, yhi, zlo, zhi = box
    Lx, Ly, Lz = xhi - xlo, yhi - ylo, zhi - zlo
    
    dx = mic_delta(pos1[0] - pos2[0], Lx)
    dy = mic_delta(pos1[1] - pos2[1], Ly)
    dz = mic_delta(pos1[2] - pos2[2], Lz)
    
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
        
        self.classification_histories: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=window_size)
        )
        self.confidence_histories: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=window_size)
        )
    
    def get_cluster_signature(self, cluster) -> str:
        elements = sorted([atom.element for atom in cluster.atoms])
        elem_str = ''.join(elements)
        charge_rounded = round(cluster.total_charge * 2) / 2
        
        signature = f"{elem_str}_{charge_rounded}_{cluster.size}"
        return signature
    
    def update_and_classify(self, cluster, timestep: int) -> Dict[str, float]:
        signature = self.get_cluster_signature(cluster)
        
        self.classification_histories[signature].append(cluster.classification.value)
        self.confidence_histories[signature].append(cluster.confidence)
        
        if len(self.classification_histories[signature]) < 3:
            return {
                "final_classification": cluster.classification.value,
                "temporal_confidence": cluster.confidence,
                "stability_score": 1.0,
                "correction_applied": False
            }
        
        recent_classifications = list(self.classification_histories[signature])
        recent_confidences = list(self.confidence_histories[signature])
        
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
        elif cluster.total_charge > self.charge_threshold:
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
        basic_result = self.classify_cluster(cluster)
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
    with open(path, "r") as f:
        lines = f.readlines()
    
    i = 0
    frame_count = 0
    n_lines = len(lines)
    
    while i < n_lines:
        while i < n_lines and not lines[i].startswith("ITEM: TIMESTEP"):
            i += 1
        if i >= n_lines:
            break
        
        timestep = int(lines[i + 1].strip())
        i += 2
        
        if not lines[i].startswith("ITEM: NUMBER OF ATOMS"):
            raise ValueError("Invalid trajectory format: missing NUMBER OF ATOMS")
        n_atoms = int(lines[i + 1].strip())
        i += 2
        
        if not lines[i].startswith("ITEM: BOX BOUNDS"):
            raise ValueError("Invalid trajectory format: missing BOX BOUNDS")
        box_lines = lines[i + 1:i + 4]
        box = []
        for line in box_lines:
            vals = line.split()
            box.extend([float(vals[0]), float(vals[1])])
        box = tuple(box)
        i += 4
        
        if not lines[i].startswith("ITEM: ATOMS"):
            raise ValueError("Invalid trajectory format: missing ATOMS")
        
        columns = lines[i].split()[2:]
        col_map = {col: idx for idx, col in enumerate(columns)}
        
        required_cols = ["id", "type", "x", "y", "z"]
        for col in required_cols:
            if col not in col_map:
                raise ValueError(f"Missing required column: {col}")
        
        i += 1
        
        if frame_count % stride == 0:
            atoms_data = []
            for j in range(n_atoms):
                parts = lines[i + j].split()
                atom_id = int(parts[col_map["id"]])
                atom_type = int(parts[col_map["type"]])
                x = float(parts[col_map["x"]])
                y = float(parts[col_map["y"]])
                z = float(parts[col_map["z"]])
                charge = float(parts[col_map["q"]]) if "q" in col_map else 0.0
                
                atoms_data.append({
                    "id": atom_id,
                    "type": atom_type,
                    "position": (x, y, z),
                    "charge": charge
                })
            
            yield timestep, box, atoms_data
        
        i += n_atoms
        frame_count += 1

def parse_bonds_file(path: str) -> Dict[int, Dict[int, List[Tuple[int, float]]]]:
    bonds_by_timestep = defaultdict(lambda: defaultdict(list))
    
    if not path or not os.path.exists(path):
        return bonds_by_timestep
    
    with open(path, "r") as f:
        lines = f.readlines()
    
    current_timestep = None
    
    for line in lines:
        line = line.strip()
        if not line:
            continue
        
        if line.startswith("#"):
            if "timestep" in line.lower():
                parts = line.replace("#", "").split()
                for i, part in enumerate(parts):
                    if part.lower() == "timestep" and i + 1 < len(parts):
                        try:
                            current_timestep = int(parts[i + 1])
                        except ValueError:
                            pass
                        break
            continue
        
        if current_timestep is None:
            continue
        
        parts = line.split()
        if len(parts) < 7:
            continue
        
        try:
            atom_id = int(parts[0])
            n_bonds = int(parts[2])
            
            if len(parts) < 3 + 2 * n_bonds + 1:
                continue
            
            neighbor_start = 3
            bo_start = neighbor_start + n_bonds + 1
            
            for i in range(n_bonds):
                neighbor_id = int(parts[neighbor_start + i])
                bond_order = float(parts[bo_start + i])
                bonds_by_timestep[current_timestep][atom_id].append((neighbor_id, bond_order))
                
        except (ValueError, IndexError):
            continue
    
    return bonds_by_timestep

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
                      bonds_data: Dict[int, List[Tuple[int, float]]] = None) -> List[Cluster]:
        
        n_atoms = len(atoms_data)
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
                position=atom_data["position"]
            )
            atoms.append(atom)
            id_to_index[atom_data["id"]] = i
        
        # Add bond order information if available
        if bonds_data:
            for atom in atoms:
                if atom.id in bonds_data:
                    for neighbor_id, bond_order in bonds_data[atom.id]:
                        atom.bond_orders[neighbor_id] = bond_order
        
        # Build connectivity using Union-Find
        uf = UnionFind(n_atoms)
        coordination_counter = Counter()
        
        # Process bonds in order of strength (greedy approach)
        all_bonds = []
        for i, atom in enumerate(atoms):
            for neighbor_id, bond_order in atom.bond_orders.items():
                if neighbor_id in id_to_index:
                    j = id_to_index[neighbor_id]
                    if i < j:  # Avoid duplicate bonds
                        all_bonds.append((i, j, bond_order, atom.element, atoms[j].element))
        
        # Sort by bond order (strongest first)
        all_bonds.sort(key=lambda x: -x[2])
        
        for i, j, bond_order, elem_i, elem_j in all_bonds:
            # Check bond order threshold
            threshold = self.pair_thresholds.get((elem_i, elem_j), 
                        self.pair_thresholds.get((elem_j, elem_i), self.default_threshold))
            
            if bond_order < threshold:
                continue
            
            # Check distance cap if specified
            distance_cap = self.distance_caps.get((elem_i, elem_j),
                          self.distance_caps.get((elem_j, elem_i), float('inf')))
            
            if distance_cap < float('inf'):
                distance = distance_pbc(atoms[i].position, atoms[j].position, box)
                if distance > distance_cap:
                    continue
            
            # Check maximum coordination constraints
            max_coord_i = self.max_coordination.get(elem_i, 20)
            max_coord_j = self.max_coordination.get(elem_j, 20)
            
            if (coordination_counter[(i, elem_i)] >= max_coord_i or
                coordination_counter[(j, elem_j)] >= max_coord_j):
                continue
            
            # Form bond
            if uf.union(i, j):
                coordination_counter[(i, elem_i)] += 1
                coordination_counter[(j, elem_j)] += 1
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

def write_comprehensive_results(clusters: List[Cluster], output_prefix: str):
    """Write comprehensive results including all functionality"""
    
    # Main surface analysis results
    surface_output = f"{output_prefix}_surface_analysis.csv"
    
    fieldnames = [
        "timestep", "cluster_id", "size", "molecular_formula", "total_charge",
        "classification", "confidence", "temporal_stability", 
        "location", "surface_fraction", "z_center", "z_min", "z_max", "z_span",
        "distance_from_top_surface", "monolayers_from_top", 
        "in_reactive_surface_layer", "surface_atoms", "bulk_atoms",
        "atom_ids", "elements", "charges", "warnings"
    ]
    
    with open(surface_output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for cluster in clusters:
            sa = cluster.surface_analysis
            result = {
                "timestep": cluster.timestep,
                "cluster_id": cluster.cluster_id,
                "size": cluster.size,
                "molecular_formula": cluster.molecular_formula,
                "total_charge": f"{cluster.total_charge:.3f}",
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
                "charges": ";".join(f"{atom.charge:.3f}" for atom in cluster.atoms),
                "warnings": ";".join(cluster.validation_warnings) if cluster.validation_warnings else ""
            }
            writer.writerow(result)
    
    return surface_output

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

def analyze_surface_chemistry_evolution(all_clusters: List[Cluster], output_prefix: str):
    """Analyze surface vs bulk chemistry evolution over time"""
    clusters_by_time = defaultdict(list)
    for cluster in all_clusters:
        clusters_by_time[cluster.timestep].append(cluster)
    
    evolution_data = []
    
    for timestep in sorted(clusters_by_time.keys()):
        clusters = clusters_by_time[timestep]
        
        surface_counts = Counter()
        bulk_counts = Counter()
        interface_counts = Counter()
        
        for cluster in clusters:
            species_key = f"{cluster.molecular_formula}_{cluster.classification.value}"
            location = cluster.surface_analysis.get("location", "unknown")
            
            if location == "surface":
                surface_counts[species_key] += 1
            elif location == "bulk":
                bulk_counts[species_key] += 1
            else:
                interface_counts[species_key] += 1
        
        all_species = set(surface_counts.keys()) | set(bulk_counts.keys()) | set(interface_counts.keys())
        
        for species in all_species:
            evolution_data.append({
                "timestep": timestep,
                "species": species,
                "surface_count": surface_counts.get(species, 0),
                "bulk_count": bulk_counts.get(species, 0),
                "interface_count": interface_counts.get(species, 0),
                "total_count": (surface_counts.get(species, 0) + 
                              bulk_counts.get(species, 0) + 
                              interface_counts.get(species, 0))
            })
    
    evolution_file = f"{output_prefix}_surface_evolution.csv"
    with open(evolution_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "timestep", "species", "surface_count", "bulk_count", 
            "interface_count", "total_count"
        ])
        writer.writeheader()
        writer.writerows(evolution_data)
    
    return evolution_file

# Main Function

def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct fragments and track their locations in a LAMMPS/ReaxFF trajectory."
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
    
    # Surface analysis parameters
    parser.add_argument("--monolayer-thickness", type=float, default=3.5, help="Monolayer thickness in A (default: 3.5)")
    parser.add_argument("--surface-layers", type=int, default=4, help="Number of surface layers (default: 4)")
    parser.add_argument("--density-bins", type=int, default=100, help="Density profile resolution (default: 100)")
    parser.add_argument("--interface-threshold", type=float, default=0.3, help="Interface detection threshold (default: 0.3)")
    
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be at least 1")
    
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
    
    # Parse bonds file
    print("Parsing bonds file...")
    bonds_by_timestep = parse_bonds_file(args.bonds)
    print(f"Found bond data for {len(bonds_by_timestep)} timesteps")
    
    # Process trajectory
    print("Reading trajectory frames...")
    all_clusters = []
    timestep_count = 0
    
    for timestep, box, atoms_data in parse_lammpstrj(args.lammpstrj, args.stride):
        timestep_count += 1
        print(f"Processing timestep {timestep} ({timestep_count})", end='\r')
        
        bonds_data = bonds_by_timestep.get(timestep, {})
        clusters = cluster_builder.build_clusters(timestep, box, atoms_data, bonds_data)
        all_clusters.extend(clusters)
    
    print(f"\nProcessed {timestep_count} timesteps")
    
    Path(args.output_prefix).parent.mkdir(parents=True, exist_ok=True)
    print("Writing fragment and species tables...")
    surface_file = write_comprehensive_results(all_clusters, args.output_prefix)
    evolution_file = analyze_surface_chemistry_evolution(all_clusters, args.output_prefix)
    
    # Write interface summary with topmost surface info
    if cluster_builder.interface_data:
        summary_file = write_interface_summary(
            cluster_builder.interface_data, 
            cluster_builder.surface_analyzer, 
            args.output_prefix
        )
    
    # Get processing statistics
    stats = cluster_builder.get_classifier_stats()
    
    print("\nAnalysis complete.")
    print(f"Total timesteps processed: {timestep_count}")
    print(f"Total clusters found: {len(all_clusters)}")
    
    # Classification statistics
    classification_counts = Counter(c.classification.value for c in all_clusters)
    location_counts = Counter(c.surface_analysis.get("location", "unknown") for c in all_clusters)
    
    print(f"\nClassification Distribution:")
    for classification, count in classification_counts.most_common():
        percentage = (count / len(all_clusters)) * 100
        print(f"  {classification}: {count} ({percentage:.1f}%)")
    
    print(f"\nSurface Location Distribution:")
    for location, count in location_counts.most_common():
        percentage = (count / len(all_clusters)) * 100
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
    if 'summary_file' in locals():
        print(f"  - {summary_file} (interface summary with topmost surface)")
    

if __name__ == "__main__":
    main()
