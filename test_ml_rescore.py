"""Fragment export and optional model regressions. Training labels here are synthetic."""
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ml_features import FEATURE_FIELDS
from ml_rescore import CLASSES, LABEL_FIELDS, Rescorer, train, training_samples, write_labels


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze(prefix, *options, dump=EXAMPLES / "ice.lammpstrj", bonds=EXAMPLES / "bonds.reax",
            check=True):
    return subprocess.run([sys.executable, str(ROOT / "enhanced_md_analyzer_complete.py"),
                           "--lammpstrj", str(dump), "--bonds", str(bonds), "--type-map",
                           str(EXAMPLES / "atom_types.csv"), "--output-prefix", str(prefix), *options],
                          text=True, capture_output=True, check=check)


def synthetic_trajectories(directory, template):
    # Two orthogonal artificial signals exercise training on both targets.
    # These values and labels are test fixtures only.
    descriptors, labels = [], []
    groups = ("train", "train", "train", "calibration", "calibration", "test", "test")
    for group, split in enumerate(groups):
        for i in range(18):
            charge_class = i % 3
            radical_class = (i // 3) % 2
            q = charge_class - 1 + group * .002
            bo = .75 + radical_class + group * .002
            row = dict(template, trajectory_id=f"fixture-{group}", timestep=100*i,
                       atom_ids="10;3001", fragment_q=q, mean_q_C=q/2+.1,
                       mean_q_O=q/2-.1, q_min=q/2-.1, q_max=q/2+.1, q_std=.1,
                       bo_mean=bo, bo_max=bo, rule_classification="ambiguous")
            descriptors.append(row)
            labels.append(dict(row, split=split, reference_charge=CLASSES["charge"][charge_class],
                               reference_radical=CLASSES["radical"][radical_class],
                               reference_source="synthetic software fixture"))
    features, sheet = directory / "fixture.csv", directory / "reviewed.csv"
    write_rows(features, FEATURE_FIELDS, descriptors)
    write_rows(sheet, LABEL_FIELDS, labels)
    return features, sheet


class FragmentExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)

    def test_export_bond_and_charge_changes_and_preserve_rule_outputs(self):
        analyze(self.base / "off")
        analyze(self.base / "on", "--ml-features", "--trajectory-id", "run")
        for path in self.base.glob("off_*"):
            self.assertEqual(path.read_bytes(), (self.base / path.name.replace("off_", "on_", 1)).read_bytes())
        f = self.base / "on_ml_features.csv"
        rows = read_rows(f)
        self.assertEqual(len(rows), 4)
        water, = [r for r in rows if r["molecular_formula"] == "H2O"]
        co, = [r for r in rows if r["molecular_formula"] == "CO"]
        self.assertEqual(water["has_previous_frame"], "0")
        self.assertEqual(water["has_previous_charges"], "0")
        self.assertEqual((co["trajectory_id"], co["timestep"], co["atom_ids"]), ("run", "100", "10;3001"))
        self.assertEqual((co["bonds_formed"], co["bonds_lost"], co["n_bonds"]), ("1", "2", "1"))
        self.assertAlmostEqual(float(co["delta_q_same_atoms"]), .8)
        self.assertEqual(co["has_previous_charges"], "1")
        sheet = self.base / "labels.csv"
        write_labels([f], sheet)
        label_rows = read_rows(sheet)
        self.assertEqual(len(label_rows), 4)
        self.assertTrue(all(not row["reference_charge"] and not row["reference_source"] for row in label_rows))
        with self.assertRaisesRegex(ValueError, "exists"):
            write_labels([f], sheet)
        with self.assertRaisesRegex(ValueError, "No reviewed charge labels"):
            training_samples([f], sheet, "charge")
        write_labels([f], sheet, ambiguous_only=True, overwrite=True)
        self.assertEqual(read_rows(sheet), [])
        with patch("ml_rescore.os.link", side_effect=OSError("hard links unavailable")):
            portable = self.base / "portable.csv"
            write_labels([f], portable)
            self.assertEqual(read_rows(portable), label_rows)

    def test_missing_charge_and_recovery_in_following_frame(self):
        dump = self.base / "trajectory"
        dump.write_text((EXAMPLES / "ice.lammpstrj").read_text().replace("6.00 0.00", "6.00 nan"))
        bonds = self.base / "bonds"
        bonds.write_text((EXAMPLES / "bonds.reax").read_text().replace("3001 1 0 2 0.00 0.0 0.00",
                                                                       "3001 1 0 2 0.00 0.0 nan"))
        analyze(self.base / "run", "--ml-features", "--trajectory-id", "missing", dump=dump, bonds=bonds)
        rows = {r["molecular_formula"]: r for r in read_rows(self.base / "run_ml_features.csv")}
        self.assertEqual((rows["C"]["n_missing_q"], rows["C"]["fragment_q"], rows["C"]["q_std"]), ("1", "", ""))
        self.assertEqual((rows["CO"]["n_missing_q"], rows["CO"]["has_previous_charges"]), ("0", "0"))
        self.assertEqual(rows["CO"]["has_previous_frame"], "1")
        self.assertEqual(rows["H2"]["has_previous_charges"], "1")

    def test_failed_analysis_preserves_previous_outputs(self):
        prefix = self.base / "run"
        self.assertIn("--trajectory-id", analyze(prefix, "--ml-features", check=False).stderr)
        self.assertEqual(list(self.base.iterdir()), [])
        analyze(prefix, "--ml-features", "--trajectory-id", "example")
        originals = {p: p.read_bytes() for p in self.base.glob("run_*")}
        broken = self.base / "bonds"
        broken.write_text((EXAMPLES / "bonds.reax").read_text().split("# Timestep 100")[0])
        proc = analyze(prefix, "--ml-features", "--trajectory-id", "example", bonds=broken, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(originals, {p: p.read_bytes() for p in self.base.glob("run_*")})

    def test_label_matching_and_split_validation(self):
        analyze(self.base / "a", "--ml-features", "--trajectory-id", "sample")
        template = next(r for r in read_rows(self.base / "a_ml_features.csv") if r["molecular_formula"] == "CO")
        f, sheet = synthetic_trajectories(self.base, template)
        labels = read_rows(sheet)
        labels[0]["atom_ids"] = "3001;10"
        write_rows(sheet, LABEL_FIELDS, labels)
        samples, _ = training_samples([f], sheet, "charge")
        self.assertEqual(len(samples["test"]), 36)
        for modified, message in [
                ([dict(labels[0], split="test"), *labels[1:]], "multiple splits"),
                ([*labels, labels[0]], "Duplicate reference"),
                ([dict(labels[0], atom_ids="1;2"), *labels[1:]], "No feature row"),
                ([dict(labels[0], reference_source=""), *labels[1:]], "independent reference"),
                ([r for r in labels if r["split"] != "calibration"], "for calibration"),
                ([r for r in labels if r["split"] != "train" or r["reference_charge"] != "anion"],
                 "missing charge classes")]:
            with self.subTest(message=message):
                write_rows(sheet, LABEL_FIELDS, modified)
                with self.assertRaisesRegex(ValueError, message):
                    training_samples([f], sheet, "charge")
        write_rows(sheet, LABEL_FIELDS, labels)
        with self.assertRaisesRegex(ValueError, "Duplicate feature row"):
            training_samples([f, f], sheet, "charge")


@unittest.skipUnless(importlib.util.find_spec("lightgbm"), "Install the ml extra for LightGBM tests")
class ModelWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        analyze(cls.base / "demo", "--ml-features", "--trajectory-id", "demo")
        cls.demo_features = cls.base / "demo_ml_features.csv"
        template = next(r for r in read_rows(cls.demo_features) if r["molecular_formula"] == "CO")
        cls.features, cls.sheet = synthetic_trajectories(cls.base, template)
        cls.models = {}
        for target in CLASSES:
            path = cls.base / (target + ".json")
            subprocess.run([sys.executable, str(ROOT / "ml_rescore.py"), "train", "--target", target,
                            "--features", str(cls.features), "--labels", str(cls.sheet), "--out", str(path)],
                           check=True, capture_output=True, text=True)
            cls.models[target] = path

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_thresholds_domain_and_separate_charge_and_radical_targets(self):
        row = read_rows(self.features)[3]
        for target, path in self.models.items():
            with self.subTest(target=target):
                scorer = Rescorer(path)
                scores = scorer.score([row, dict(row, rule_classification="radical"), dict(row, n_other=1),
                                       dict(row, n_missing_q=1, fragment_q=""), dict(row, n_C=5),
                                       dict(row, n_C=0, n_H=1)])
                self.assertEqual([s["status"] for s in scores], ["candidate", "rule_retained", "unsupported_elements",
                                                                  "missing_charge", "outside_training_domain",
                                                                  "outside_training_domain"])
                expected = "anion" if target == "charge" else "radical"
                self.assertEqual(scores[0]["candidate_label"], expected)
                self.assertGreaterEqual(scores[0]["top_probability"], .9)
                self.assertAlmostEqual(sum(scores[0]["p_"+c] for c in CLASSES[target]), 1.)
                self.assertTrue(all("candidate_label" not in s for s in scores[1:]))
                self.assertTrue(all("top_label" not in s for s in scores[2:]))
                self.assertEqual(Rescorer(path, 1.).score([row])[0]["status"], "review")
                model = json.loads(path.read_text())
                self.assertEqual(model["test"]["trajectories"], 2)
                self.assertEqual(model["test"]["rows"], 36)
                self.assertEqual(model["test"]["candidate_rows"], 36)

    def test_test_labels_do_not_affect_fit_or_calibration(self):
        original = json.loads(self.models["charge"].read_text())
        labels = read_rows(self.sheet)
        classes = CLASSES["charge"]
        for row in labels:
            if row["split"] == "test":
                row["reference_charge"] = classes[(classes.index(row["reference_charge"]) + 1) % len(classes)]
        changed = self.base / "changed-test-labels.csv"
        write_rows(changed, LABEL_FIELDS, labels)
        refit = train([self.features], changed, "charge", .9)
        self.assertEqual(refit["booster"], original["booster"])
        self.assertEqual(refit["temperature"], original["temperature"])
        self.assertNotEqual(refit["references_sha256"], original["references_sha256"])
        self.assertLess(refit["test"]["accuracy"], original["test"]["accuracy"])

    def test_single_pass_and_standalone_scoring_agree(self):
        # A constructed charge produces an ambiguous CO through the actual rules.
        dump = self.base / "adjusted.lammpstrj"
        dump.write_text((EXAMPLES / "ice.lammpstrj").read_text().replace("4.00 0.20", "4.00 0.75"))
        analyze(self.base / "baseline", dump=dump)
        analyze(self.base / "scored", "--ml-model", str(self.models["charge"]), "--trajectory-id", "new", dump=dump)
        for path in self.base.glob("baseline_*"):
            self.assertEqual(path.read_bytes(), (self.base / path.name.replace("baseline_", "scored_", 1)).read_bytes())
        standalone = self.base / "standalone.csv"
        subprocess.run([sys.executable, str(ROOT / "ml_rescore.py"), "predict", "--model", str(self.models["charge"]),
                        "--features", str(self.base / "scored_ml_features.csv"), "--out", str(standalone)],
                       check=True, capture_output=True, text=True)
        self.assertEqual(standalone.read_bytes(), (self.base / "scored_ml_predictions.csv").read_bytes())
        rows = read_rows(standalone)
        self.assertEqual(len(rows), 4)
        co, = [r for r in rows if r["molecular_formula"] == "CO"]
        self.assertEqual(co["rule_classification"], "ambiguous")
        self.assertEqual(co["status"], "candidate")
        self.assertEqual(len(co["model_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
