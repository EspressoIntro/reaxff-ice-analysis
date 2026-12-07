"""Train and audit optional LightGBM models for ReaxFF fragment labels."""
import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ml_features import CONTEXT_FIELDS, FEATURES, FEATURE_FIELDS, KEY_FIELDS


MODEL_FORMAT = "reaxff-ice-fragment-lightgbm-1"
CLASSES = {"charge": ("anion", "neutral", "cation"), "radical": ("closed_shell", "radical")}
SPLITS = ("train", "calibration", "test")
LABEL_FIELDS = KEY_FIELDS + ("molecular_formula", "rule_classification", "split",
                            "reference_charge", "reference_radical", "reference_source")
SCORE_FIELDS = KEY_FIELDS + ("molecular_formula", "rule_classification", "target",
                            "model_sha256", "status", "top_label", "top_probability",
                            "candidate_label", "min_confidence")


def backend():
    try:
        import lightgbm
    except ImportError as exc:
        raise ValueError('Install the ML extra from the source directory: python -m pip install ".[ml]"') from exc
    return lightgbm


@contextmanager
def atomic_text(path, *, replace=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                            prefix="." + path.name, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.close()
            if replace:
                os.replace(temporary, path)
            else:
                # A concurrent template export must preserve an existing label sheet.
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    raise
                except OSError:
                    # Some removable and network filesystems do not support hard links.
                    with path.open("x"):
                        pass
                    try:
                        os.replace(temporary, path)
                    except OSError:
                        path.unlink()
                        raise
        finally:
            handle.close()
            if temporary.exists():
                temporary.unlink()


def csv_rows(paths, required):
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            missing = set(required) - set(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
            yield from reader


def row_key(row):
    trajectory = row["trajectory_id"].strip()
    ids = sorted(int(token) for token in row["atom_ids"].split(";"))
    if not trajectory or ids[0] <= 0 or len(set(ids)) != len(ids):
        raise ValueError(f"Invalid fragment key: {trajectory!r}, {row['atom_ids']!r}")
    return trajectory, int(row["timestep"]), ";".join(str(i) for i in ids)


def input_status(row):
    if int(row["n_other"]) != 0:
        return "unsupported_elements"
    if int(row["n_missing_q"]) != 0:
        return "missing_charge"
    return ""


def feature_vector(row):
    values = [float(row[name]) for name in FEATURES]
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"Nonfinite descriptor for fragment {row_key(row)}")
    return values


def write_labels(paths, output, ambiguous_only=False, overwrite=False):
    if output.exists() and not overwrite:
        raise ValueError(f"{output} exists. Choose a new label sheet or pass --overwrite.")
    with atomic_text(output, replace=overwrite) as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in csv_rows(paths, FEATURE_FIELDS):
            if not ambiguous_only or row["rule_classification"] == "ambiguous":
                writer.writerow({key: row[key] for key in LABEL_FIELDS if key in CONTEXT_FIELDS})


def training_samples(paths, label_path, target):
    reference = "reference_" + target
    classes = CLASSES[target]
    by_key, groups = {}, {}
    for row in csv_rows([label_path], KEY_FIELDS + ("split", reference, "reference_source")):
        state = (row[reference] or "").strip()
        if not state:
            continue
        key = row_key(row)
        split = (row["split"] or "").strip()
        source = (row["reference_source"] or "").strip()
        if split not in SPLITS or state not in classes or not source:
            raise ValueError(f"{key}: supply a split, an independent reference source and a {target} label from {classes}")
        if key in by_key:
            raise ValueError(f"Duplicate reference for fragment {key}")
        if groups.setdefault(key[0], split) != split:
            raise ValueError(f"Trajectory {key[0]!r} appears in multiple splits")
        by_key[key] = (split, state, source)
    if not by_key:
        raise ValueError(f"No reviewed {target} labels in {label_path}")
    matched = {}
    for row in csv_rows(paths, FEATURE_FIELDS):
        key = row_key(row)
        if key not in by_key:
            continue
        if key in matched:
            raise ValueError(f"Duplicate feature row for fragment {key}")
        status = input_status(row)
        if status:
            raise ValueError(f"Labeled fragment {key} is ineligible: {status}")
        matched[key] = (feature_vector(row), row["rule_classification"])
    if len(matched) != len(by_key):
        key = next(k for k in by_key if k not in matched)
        raise ValueError(f"No feature row for labeled fragment {key}")

    samples = {split: [] for split in SPLITS}
    digest = hashlib.sha256()
    for key in sorted(by_key):
        split, label, source = by_key[key]
        vector, rule = matched[key]
        samples[split].append((key[0], vector, classes.index(label), rule))
        digest.update(json.dumps([key, vector, split, label, source, rule], allow_nan=False).encode())
        digest.update(b"\n")
    for split, rows in samples.items():
        if not rows:
            raise ValueError(f"No reviewed {target} fragments for {split}. Assign independent trajectories to all three splits.")
        if split != "test":
            support = {classes[r[2]] for r in rows}
            if support != set(classes):
                raise ValueError(f"{split} is missing {target} classes: {sorted(set(classes) - support)}")
    return samples, digest.hexdigest()


def weighted_arrays(rows):
    counts = Counter(row[0] for row in rows)
    weights = np.asarray([1.0 / counts[row[0]] for row in rows])
    weights *= len(rows) / weights.sum()
    return (np.asarray([row[1] for row in rows], dtype=float),
            np.asarray([row[2] for row in rows], dtype=int), weights)


def probabilities(margins, temperature):
    logits = np.asarray(margins, dtype=float) / temperature
    if logits.ndim != 2 or not np.isfinite(logits).all():
        raise ValueError("The model returned invalid class margins")
    logits -= logits.max(axis=1, keepdims=True)
    exponents = np.exp(logits)
    return exponents / exponents.sum(axis=1, keepdims=True)


def log_loss(probs, labels, weights):
    observed = probs[np.arange(len(labels)), labels]
    return float(np.average(-np.log(np.maximum(observed, 1e-15)), weights=weights))


def domain_status(vector, domain):
    counts = vector[:3]  # n_C, n_H, n_O, in schema order
    if any(n and not present for n, present in zip(counts, domain["elements_present"])):
        return "outside_training_domain"
    if not domain["min_atoms"] <= sum(counts) <= domain["max_atoms"]:
        return "outside_training_domain"
    return ""


def evaluate(booster, temperature, rows, classes, threshold, domain):
    x, y, weights = weighted_arrays(rows)
    probs = probabilities(booster.predict(x, raw_score=True, num_threads=1), temperature)
    correct = probs.argmax(axis=1) == y
    eligible = np.asarray([not domain_status(vector, domain) for vector in x])
    ambiguous = np.asarray([row[3] == "ambiguous" for row in rows])
    gate = eligible & ambiguous & (probs.max(axis=1) >= threshold)
    counts = {label: int((y == i).sum()) for i, label in enumerate(classes)}
    return {"rows": len(rows), "trajectories": len({row[0] for row in rows}),
            "support_by_class": counts, "accuracy": float(np.average(correct, weights=weights)),
            "log_loss": log_loss(probs, y, weights),
            "ambiguous_rows": int(ambiguous.sum()), "in_domain_rows": int(eligible.sum()),
            "candidate_rows": int(gate.sum()),
            "candidate_accuracy": float(np.average(correct[gate], weights=weights[gate])) if gate.any() else None}


def train(paths, labels, target, threshold):
    lightgbm = backend()
    classes = CLASSES[target]
    samples, fingerprint = training_samples(paths, labels, target)
    x, y, weights = weighted_arrays(samples["train"])
    data = lightgbm.Dataset(x, label=y, weight=weights, feature_name=list(FEATURES))
    params = {"objective": "multiclass", "num_class": len(classes), "num_leaves": 7,
              "learning_rate": 0.06, "min_data_in_leaf": 4, "min_data_in_bin": 1,
              "verbosity": -1, "seed": 1729, "num_threads": 1,
              "deterministic": True, "force_col_wise": True}
    booster = lightgbm.train(params, data, num_boost_round=80)
    if not booster.feature_importance().any():
        raise ValueError("Training produced no tree splits. Supply more varied independently labeled fragments.")
    cx, cy, cw = weighted_arrays(samples["calibration"])
    margins = booster.predict(cx, raw_score=True, num_threads=1)
    # Pick a scalar temperature on separate trajectories. Prefer 1 in a tie.
    grid = sorted(np.geomspace(0.25, 4.0, 81), key=lambda t: abs(math.log(t)))
    temperature = float(min(grid, key=lambda t: log_loss(probabilities(margins, t), cy, cw)))
    sizes = x[:, :3].sum(axis=1)
    domain = {"min_atoms": int(sizes.min()), "max_atoms": int(sizes.max()),
              "elements_present": (x[:, :3].max(axis=0) > 0).tolist()}
    return {"format": MODEL_FORMAT, "backend_version": lightgbm.__version__,
            "target": target, "classes": list(classes), "features": list(FEATURES),
            "min_confidence": threshold, "temperature": temperature, "domain": domain,
            "references_sha256": fingerprint,
            "trajectories": {k: sorted({row[0] for row in rows}) for k, rows in samples.items()},
            "test": evaluate(booster, temperature, samples["test"], classes, threshold, domain),
            "booster": booster.model_to_string()}


class Rescorer:
    def __init__(self, model_path, threshold=None):
        raw = model_path.read_bytes()
        model = json.loads(raw)
        if not isinstance(model, dict) or model.get("format") != MODEL_FORMAT:
            raise ValueError("Unrecognized ReaxFF fragment model format")
        required = {"target", "classes", "features", "temperature", "min_confidence", "domain", "booster"}
        if required - model.keys():
            raise ValueError("Missing model fields: " + ", ".join(sorted(required - model.keys())))
        self.target = model["target"]
        self.classes = CLASSES.get(self.target)
        if (not self.classes or list(self.classes) != model["classes"]
                or model["features"] != list(FEATURES)):
            raise ValueError("Incompatible fragment feature schema or target classes")
        self.temperature = float(model["temperature"])
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("Invalid calibration temperature")
        self.threshold = confidence(model["min_confidence"] if threshold is None else threshold)
        self.domain = model["domain"]
        if (len(self.domain["elements_present"]) != 3 or self.domain["min_atoms"] < 1
                or self.domain["max_atoms"] < self.domain["min_atoms"]):
            raise ValueError("Invalid model training domain")
        self.digest = hashlib.sha256(raw).hexdigest()
        self.booster = backend().Booster(model_str=model["booster"])
        if (self.booster.feature_name() != list(FEATURES)
                or self.booster.num_model_per_iteration() != len(self.classes)):
            raise ValueError("The embedded LightGBM model and its metadata disagree")
        self.fields = SCORE_FIELDS + tuple("p_" + label for label in self.classes)

    def score(self, rows):
        records, vectors, positions = [], [], []
        for i, row in enumerate(rows):
            trajectory, step, ids = row_key(row)
            record = {"trajectory_id": trajectory, "timestep": step, "atom_ids": ids,
                      "molecular_formula": row["molecular_formula"],
                      "rule_classification": row["rule_classification"], "target": self.target,
                      "model_sha256": self.digest, "min_confidence": self.threshold,
                      "status": input_status(row)}
            records.append(record)
            if record["status"]:
                continue
            vector = feature_vector(row)
            record["status"] = domain_status(vector, self.domain)
            if not record["status"]:
                positions.append(i)
                vectors.append(vector)
        if vectors:
            raw = self.booster.predict(np.asarray(vectors), raw_score=True, num_threads=1)
            for idx, probs in zip(positions, probabilities(raw, self.temperature)):
                record = records[idx]
                best = int(probs.argmax())
                record["top_label"] = self.classes[best]
                record["top_probability"] = float(probs[best])
                record.update(("p_" + c, float(p)) for c, p in zip(self.classes, probs))
                if record["rule_classification"] != "ambiguous":
                    record["status"] = "rule_retained"
                elif probs[best] < self.threshold:
                    record["status"] = "review"
                else:
                    record["status"] = "candidate"
                    record["candidate_label"] = self.classes[best]
        return records

    def write_predictions(self, paths, output):
        rows = csv_rows(paths, FEATURE_FIELDS)
        with atomic_text(output) as handle:
            writer = csv.DictWriter(handle, fieldnames=self.fields)
            writer.writeheader()
            while True:
                batch = list(islice(rows, 1024))
                if not batch:
                    break
                writer.writerows(self.score(batch))


def confidence(value):
    value = float(value)
    if not 0 < value <= 1:
        raise ValueError("Minimum confidence must be greater than 0 and at most 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version="%(prog)s 1.2")
    commands = parser.add_subparsers(dest="command", required=True)
    labels = commands.add_parser("labels", help="Create an empty reference sheet keyed to actual fragments")
    labels.add_argument("--ambiguous-only", action="store_true")
    labels.add_argument("--overwrite", action="store_true", help="Replace an existing reference sheet")
    fit = commands.add_parser("train", help="Fit, calibrate and test using independent trajectories")
    fit.add_argument("--labels", type=Path, required=True)
    fit.add_argument("--target", choices=CLASSES, required=True)
    fit.add_argument("--min-confidence", type=confidence, default=0.90)
    predict = commands.add_parser("predict", help="Write per-fragment scores and review decisions")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--min-confidence", type=confidence, help="Override the model's review threshold")
    for sub in (labels, fit, predict):
        sub.add_argument("--features", type=Path, nargs="+", required=True, help="One or more exported ML feature CSVs")
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        inputs = list(args.features)
        if args.command == "predict":
            inputs.append(args.model)
        elif args.command == "train":
            inputs.append(args.labels)
        resolved = [p.resolve() for p in inputs]
        if len(set(resolved)) != len(resolved) or args.out.resolve() in resolved:
            raise ValueError("Choose distinct input and output paths")
        if args.command == "labels":
            write_labels(args.features, args.out, args.ambiguous_only, args.overwrite)
        elif args.command == "train":
            model = train(args.features, args.labels, args.target, args.min_confidence)
            with atomic_text(args.out) as out:
                json.dump(model, out, allow_nan=False, indent=2)
                out.write("\n")
            print(json.dumps(model["test"], indent=2))
        else:
            Rescorer(args.model, args.min_confidence).write_predictions(args.features, args.out)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
