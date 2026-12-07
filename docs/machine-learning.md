# Reviewing fragment charge and radical assignments

Use this workflow to examine C/H/O fragments whose rule-based classification is ambiguous. A charge model distinguishes anions, neutrals and cations. A separate model distinguishes closed-shell fragments and radicals, so a radical ion can carry both assignments. Each prediction refers to the whole fragment. Locating an unpaired electron on a particular atom requires additional evidence.

## Export fragments

From the extracted source directory, run the example below. Feature export and label preparation work with the base installation.

```shell
python -m pip install .
reaxff-ice --lammpstrj examples/ice.lammpstrj --bonds examples/bonds.reax --type-map examples/atom_types.csv --output-prefix results/demo --ml-features --trajectory-id demo
reaxff-ml labels --features results/demo_ml_features.csv --out results/labels.csv
```

The example writes four feature rows. At timestep 100 the CO row contains atoms `10;3001`. Its `bonds_formed` value is 1 and its `bonds_lost` value is 2 because oxygen gained a carbon neighbor and lost two hydrogen neighbors. The example illustrates the format. It contains no reference labels.

For your data, use the same bond-order cutoffs, surface settings and sampling stride for training and application. Assign one stable `--trajectory-id` to each independent run. Each row records its timestep and its sorted atom IDs. Descriptors include elemental counts, partial-charge statistics, accepted bond orders, coordination, position relative to the surface, and persistence of the fragment graph over up to seven observations. Bond and charge changes compare adjacent **analyzed** frames. Charge changes follow the current fragment’s atom IDs back into the preceding frame, including across splits. A zero previous-frame flag identifies unavailable history.

To export the standard three-energy ensemble in Bash, run the following from the source directory.

```bash
ROOT=/path/to/Collision_SIM TRAJECTORY_PREFIX=water PROJECTILE_ID=3001 bash run_1eV_5eV_10eV_30trj_species_analysis.sh --ml-features
```

The ensemble labels its first trajectory at 1 eV `water-1eV-run1`. Its `analysis_manifest.csv` includes an `ml_features_csv` column. Pass the feature CSVs to `reaxff-ml labels --features` together to create one review sheet. In shells that expand wildcards, an ensemble's feature files match `/path/to/Collision_SIM/energy_species_ml_features/runs/*/*/*_ml_features.csv`. You can also pass each filename explicitly.

## Prepare independent reference labels

Keep the original trajectory, timestep and atom IDs. Fill the following columns for every reviewed fragment. Leave a target blank when its state is uncertain. The trainer ignores unlabeled rows for that target.

| Column | Value |
| --- | --- |
| `split` | `train`, `calibration` or `test`. Keep each physical trajectory in a single split. Keep restarts and correlated replicas together. |
| `reference_charge` | `anion`, `neutral` or `cation`, based on an independently supported assignment for those atoms. The target records the sign of the charge. |
| `reference_radical` | `closed_shell` or `radical`, based on independent electronic-state evidence for the fragment. |
| `reference_source` | A traceable calculation, dataset record or documented assignment. For an electronic-structure calculation, record the geometry and electronic-state evidence used to assign this fragment. |

The rule label, summed ReaxFF partial charges and neutral Gasteiger charges are useful for comparison. Copying any of them into the reference column would train the model to reproduce that proxy. Sample multiple independent impacts and cover the chemical environments of interest, including ambiguous cases. Use `labels --ambiguous-only` for a focused review sheet. An existing label sheet is protected unless you request `--overwrite`.

## Train and evaluate

Install the optional dependency. The commands below assume three or more independent trajectories, reviewed labels in `data/labels.csv` and feature exports under `data/`. Supply the filenames that belong to your dataset.

```shell
python -m pip install ".[ml]"
reaxff-ml train --features data/run1_ml_features.csv data/run2_ml_features.csv data/run3_ml_features.csv --labels data/labels.csv --target charge --out models/charge.json
reaxff-ml train --features data/run1_ml_features.csv data/run2_ml_features.csv data/run3_ml_features.csv --labels data/labels.csv --target radical --out models/radical.json
```

Use all target classes in both the training and calibration splits. The fitting stage trains a LightGBM ensemble. The calibration stage fits one temperature to its class probabilities. Both stages give equal total weight to each trajectory. The held-out test split supplies accuracy, log loss, support by class, and the number and accuracy of high-confidence candidates among ambiguous fragments. Read the metrics printed by the command or under `test` in the model JSON. An empty candidate set has no candidate accuracy.

The model records its target, feature schema, LightGBM version, trajectory split, reference-data fingerprint and native tree model. This release supplies no pretrained weights or reference-label dataset. Test the model on held-out trajectories representative of the ice composition and impact conditions where you intend to use it.

## Score a trajectory

```shell
reaxff-ml predict --model models/charge.json --features results/demo_ml_features.csv --out results/demo_charge_review.csv
reaxff-ml predict --model models/radical.json --features results/demo_ml_features.csv --out results/demo_radical_review.csv
```

To analyze raw inputs and score one model in a single command, pass `--ml-model models/charge.json --trajectory-id run04` to `reaxff-ice` alongside your trajectory, bonds, type map and output prefix. The command writes both `_ml_features.csv` and `_ml_predictions.csv`.

| Review status | Interpretation |
| --- | --- |
| `candidate` | The rules marked the fragment ambiguous and the top calibrated probability meets the threshold. The suggested label appears in `candidate_label`. |
| `review` | The rules marked the fragment ambiguous and the model score falls below the threshold. The CSV retains every class probability for inspection. |
| `rule_retained` | The rules assigned a class. The CSV includes model probabilities for comparison. |
| `missing_charge`, `unsupported_elements`, `outside_training_domain` | The model abstained. It requires finite charge for every atom, C/H/O composition, elements observed in training, and a fragment size within the training range. |

The default candidate threshold is 0.90. Set `--min-confidence` at training time to evaluate another threshold, or at prediction time to inspect a different review cutoff. A score of 0.90 requires validation on representative data before interpreting it as a 90% success rate. The size and element checks cover only two potential sources of extrapolation.

The review file includes the SHA-256 fingerprint of the model. The surface analysis and ensemble branching tables use the original rule labels. To exercise the software with constructed test data, install the ML extra and run `python -m unittest -v test_ml_rescore` from the source directory.
