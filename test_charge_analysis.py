"""Small charge regressions. Set LUNAR_DIR to include the upstream integration test."""
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from enhanced_md_analyzer_complete import (Atom, Cluster, ClusterType,
                                          EfficientTemporalClassifier, EnhancedClusterBuilder)
from lunar_reference import LunarReference, cho_connectivity
from reaxff_frames import DumpFrame, bond_frames, matched_frames, resolve_charges
from summarize_energy_ensembles import read_projectile_states

ROOT = Path(__file__).resolve().parent
BOX = (0., 10., 0., 10., 0., 10.)


def make_dump(step=0, include_q=True):
    coords = [(101, 1, 6, 5, 5, 1.), (4, 2, 2, 2, 2, -.8),
              (7, 3, 2.96, 2, 2, .4), (3, 3, 1.76, 2.93, 2, .4)]
    return (f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n4\n"
            "ITEM: BOX BOUNDS pp pp ff\n0 10\n0 10\n0 10\n"
            + "ITEM: ATOMS id type x y z" + (" q" if include_q else "") + "\n"
            + "".join(" ".join(map(str, a if include_q else a[:-1]))+"\n" for a in coords))


def make_bonds(step=0, include_q=True):
    rows = ["3 3 1 4 2 1.0 1 0 .399", "4 2 2 7 3 2 1 1 2 0 -.798",
            "101 1 0 1 0 0 1.000", "7 3 1 4 2 1 1 0 .399"]
    header = "# id type nb id_1...id_nb mol bo_1...bo_nb abo nlp"
    return (f"# Timestep {step}\n" + header + (" q" if include_q else "") + "\n"
            + "".join((row if include_q else row.rsplit(" ", 1)[0])+"\n" for row in rows))


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class ChargeInputs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.dump = self.base / "traj"
        self.bonds = self.base / "bonds"
        (self.base / "types.csv").write_text("type,element\n1,C\n2,O\n3,H\n")

    def run_cli(self, prefix, *args, ok=True):
        run = subprocess.run([sys.executable, str(ROOT/"enhanced_md_analyzer_complete.py"),
                              "--lammpstrj", str(self.dump), "--bonds", str(self.bonds),
                              "--type-map", str(self.base/"types.csv"), "--output-prefix",
                              str(self.base/prefix), *args], capture_output=True, text=True)
        self.assertEqual(run.returncode == 0, ok, run.stderr)
        return run

    def test_id_timestep_fallback_and_missing(self):
        self.dump.write_text(make_dump(10, False) + make_dump(20))
        self.bonds.write_text(make_bonds(0) + make_bonds(10) + make_bonds(20))
        result = []
        for frame, bonds in matched_frames(self.dump, self.bonds):
            result.append(resolve_charges(frame, bonds))
            self.assertEqual(frame.atoms[0]["charge"], 1.)
        self.assertEqual(result[0]["n_q_bonds"], 4)
        self.assertEqual(result[1]["n_q_trajectory"], 4)
        self.assertAlmostEqual(float(result[1]["max_abs_dump_bonds_delta_e"]), .002)
        self.assertEqual(float(result[0]["sum_reaxff_q_e"]), 1.)
        self.dump.write_text(make_dump(include_q=False))
        self.bonds.write_text(make_bonds(include_q=False))
        self.run_cli("missing")
        sf = self.base/"missing_surface_analysis.csv"
        for row in csv_rows(sf):
            self.assertEqual(row["total_charge"], "")
            self.assertEqual(row["classification"], "ambiguous")
            self.assertEqual(row["history_frames"], "0")
        _, states = read_projectile_states(sf, 101)
        self.assertIsNone(states[0].charge)
        self.assertEqual(csv_rows(self.base/"missing_charge_balance.csv")[0]["sum_reaxff_q_e"], "")

    def test_partial_missing_and_zero(self):
        self.dump.write_text(make_dump().replace("5 5 1.0", "5 5 nan"))
        self.bonds.write_text(make_bonds().replace("1 0 0 1.000", "1 0 0 0.000"))
        frame, bonds = next(matched_frames(self.dump, self.bonds))
        row = resolve_charges(frame, bonds)
        self.assertEqual(row["n_q_bonds"], 1)
        self.assertEqual(frame.atoms[0]["charge"], 0.)
        self.dump.write_text(make_dump().replace("2 2 2 -0.8", "2 2 2 nan"))
        self.bonds.write_text(make_bonds(include_q=False))
        self.run_cli("partial")
        by_formula = {r["molecular_formula"]:r for r in csv_rows(self.base/"partial_surface_analysis.csv")}
        self.assertEqual(float(by_formula["C"]["total_charge"]), 1.)
        self.assertEqual(by_formula["H2O"]["total_charge"], "")
        self.assertEqual(by_formula["H2O"]["classification"], "ambiguous")

    def test_missing_frame_and_partial_topology(self):
        self.dump.write_text(make_dump() + make_dump(10))
        self.bonds.write_text(make_bonds())
        self.assertIn("No matching bonds frame", self.run_cli("bad", ok=False).stderr)
        self.assertFalse((self.base/"bad_surface_analysis.csv").exists())
        self.dump.write_text(make_dump())
        self.bonds.write_text(make_bonds().replace("101 1 0 1 0 0 1.000\n", ""))
        self.assertIn("Incomplete atom match", self.run_cli("bad", ok=False).stderr)

    def test_all_isolated_and_no_q_header(self):
        self.bonds.write_text("# Timestep 4\n# id type nb id_1...id_nb mol bo_1...bo_nb abo nlp\n"
                              "31 1 0 1 0 1\n51 1 0 2 0 0\n")
        frame = next(bond_frames(self.bonds))
        self.assertEqual(frame.neighbors, {31:[], 51:[]})
        self.assertEqual(frame.charges, {})

    @unittest.skipUnless(os.getenv("LUNAR_DIR"), "Set LUNAR_DIR to test the official LUNAR code")
    def test_lunar_end_to_end(self):
        self.dump.write_text(make_dump() + make_dump(10))
        self.bonds.write_text(make_bonds() + make_bonds(10))
        self.run_cli("on", "--lunar-dir", os.environ["LUNAR_DIR"])
        self.run_cli("off")
        self.assertEqual((self.base/"on_surface_analysis.csv").read_bytes(),
                         (self.base/"off_surface_analysis.csv").read_bytes())
        rows = csv_rows(self.base/"on_charge_comparison.csv")[:4]
        isolated = next(r for r in rows if r["atom_id"] == "101")
        self.assertEqual(isolated["reference_status"], "isolated_atom")
        self.assertEqual(float(isolated["q_reaxff_e"]), 1.)
        self.assertEqual(isolated["q_gasteiger_neutral_e"], "")
        water = [r for r in rows if r["molecular_formula"] == "H2O"]
        self.assertTrue(all(r["reference_status"] == "ok" for r in water))
        self.assertAlmostEqual(sum(float(r["q_gasteiger_neutral_e"]) for r in water), 0., places=6)
        self.assertLess(float(next(r["q_gasteiger_neutral_e"] for r in water if r["element"] == "O")), 0)
        self.assertEqual(len({r["fragment_centered_rms_e"] for r in water}), 1)
        self.assertAlmostEqual(sum(float(r["centered_delta_e"]) for r in water), 0., places=6)
        self.run_cli("only", "--lunar-dir", os.environ["LUNAR_DIR"], "--charge-atom-id", "101")
        only = csv_rows(self.base/"only_charge_comparison.csv")
        self.assertEqual([r["atom_id"] for r in only], ["101", "101"])


def fragment(elements, coords, pairs, ids=None):
    ids = ids or list(range(1, len(elements)+1))
    atoms = [Atom(i,e,0.,p) for i,e,p in zip(ids,elements,coords)]
    for i,j in pairs:
        atoms[i].bond_orders[atoms[j].id] = .9
        atoms[j].bond_orders[atoms[i].id] = .9
        atoms[i].coordination += 1
        atoms[j].coordination += 1
    return Cluster(atoms, 1, 0)


class FragmentIdentity(unittest.TestCase):
    def test_only_accepted_bonds_set_coordination_and_connectivity(self):
        builder = EnhancedClusterBuilder({1:"H", 2:"C", 3:"O"},
                                         pair_thresholds={("C", "O"): .70})
        atoms = [{"id": i, "type": i, "position": (float(i), 0., 0.), "charge": 0.}
                 for i in (1,2,3)]
        # One-directional edges are valid here and the carbon-oxygen contact is weak.
        edges = {3: [(2, .65)], 2: [(1, .90)], 1: []}
        fragments = builder.build_clusters(0, BOX, atoms, edges)
        self.assertEqual(sorted(c.molecular_formula for c in fragments), ["CH","O"])
        edges[3] = [(2, .8)]
        connected, = builder.build_clusters(1, BOX, atoms, edges)
        self.assertEqual(cho_connectivity(connected.atoms), "H-C-O")
        edges[3].append((1, .85))
        ring, = builder.build_clusters(2, BOX, atoms, edges)
        self.assertTrue(all(a.coordination == 2 for a in ring.atoms))

    def test_temporal_identity_and_recombination(self):
        history = EfficientTemporalClassifier()
        a = fragment("C", [(0,0,0)], [], [101])
        b = fragment("C", [(2,0,0)], [], [102])
        for step in range(7):
            for c, label in ((a,ClusterType.CATION),(b,ClusterType.RADICAL)):
                c.classification, c.confidence = label, .8
                r = history.update_and_classify(c, step)
                self.assertEqual(r["final_classification"], label.value)
                self.assertEqual(c.history_frames, step+1)
        history.update_and_classify(b, 7)
        history.update_and_classify(a, 8)
        self.assertEqual(a.history_frames, 1)

    def test_cho_isomers_restart_history(self):
        coord = [(1,1,1),(2,1,1),(3,1,1)]
        hco = fragment("HCO", coord, [(0,1),(1,2)])
        hoc = fragment("HCO", coord, [(0,2),(1,2)])
        self.assertEqual(cho_connectivity(hco.atoms), "H-C-O")
        self.assertEqual(cho_connectivity(hoc.atoms), "H-O-C")
        history = EfficientTemporalClassifier()
        for step, c in enumerate((hco, hco, hoc)):
            history.update_and_classify(c, step)
        self.assertEqual(hoc.history_frames, 1)

    @unittest.skipUnless(os.getenv("LUNAR_DIR"), "Set LUNAR_DIR to test the official LUNAR code")
    def test_templates_rings_and_periodic_boundaries(self):
        ref = LunarReference(os.environ["LUNAR_DIR"])
        frame = DumpFrame(0, BOX, (True,True,False), False, [])
        co = fragment("CO", [(1,1,1),(2,1,1)], [(0,1)])
        self.assertTrue(all(r["reference_status"] == "ok_CO_template" for r in ref.rows(co,frame)))
        oh = fragment("OH", [(1,1,1),(2,1,1)], [(0,1)])
        self.assertTrue(all(r["q_gasteiger_neutral_e"] == "" for r in ref.rows(oh,frame)))
        frame.tilted = True
        self.assertEqual(next(ref.rows(co,frame))["reference_status"], "triclinic_cell")
        frame.tilted = False
        water = fragment("OHH", [(9.8,5,6),(.76,5,6),(9.56,5.93,6)], [(0,1),(0,2)])
        image = fragment("OHH", [(4.8,5,6),(5.76,5,6),(4.56,5.93,6)], [(0,1),(0,2)])
        values = [r["q_gasteiger_neutral_e"] for r in ref.rows(water,frame)]
        self.assertEqual(values, [r["q_gasteiger_neutral_e"] for r in ref.rows(image,frame)])
        before = next(ref.rows(water,frame))["fragment_centered_rms_e"]
        for atom in water.atoms:
            atom.charge += .25
        shifted = Cluster(water.atoms, 1, 0)
        row = next(ref.rows(shifted,frame))
        self.assertEqual(float(row["fragment_q_reaxff_e"]), .75)
        self.assertEqual(row["fragment_centered_rms_e"], before)
        tri = fragment("CCC", [(1,1,1),(2,1,1),(1.5,1.85,1)], [(0,1),(1,2),(0,2)])
        self.assertEqual([r["hybridization"] for r in ref.rows(tri,frame)], ["Sp3"]*3)
        unknown = fragment(["Xe","C","H"], [(1,1,1),(2,1,1),(3,1,1)], [(0,1),(1,2)])
        self.assertEqual(next(ref.rows(unknown,frame))["reference_status"], "missing_parameters")


if __name__ == "__main__":
    unittest.main()
