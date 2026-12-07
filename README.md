# ReaxFF ice analysis · v1.2

Reconstruct fragments from LAMMPS/ReaxFF trajectories of ion impacts on ice. The analyzer records atom IDs, molecular formulas, candidate ion and radical classes, and the location of each fragment relative to the ice surface. The ensemble tool follows a projectile carbon atom and summarizes product branching and water loss by collision energy.

Version 1.2 adds an optional LightGBM workflow for reviewing ambiguous fragment assignments. Train separate models for charge state and radical character using independently labeled trajectories. Predictions go to a review CSV. The ensemble tables continue to use the rule-based classifications. The optional LUNAR comparison from v1.1 gives per-atom neutral Gasteiger charges for the same connectivity.

[Download v1.2 source](https://github.com/EspressoIntro/reaxff-ice-analysis/archive/refs/heads/release/v1.2.zip) · [v1.1 Gasteiger update](https://github.com/EspressoIntro/reaxff-ice-analysis/archive/refs/heads/release/v1.1.zip) · [v1.0 baseline](https://github.com/EspressoIntro/reaxff-ice-analysis/archive/refs/heads/release/v1.0.zip)

## First run

Download the source archive for this version and extract it, or clone the repository. Open a terminal in the folder containing `pyproject.toml`. The Python commands below work in PowerShell, macOS terminals and Linux shells. Python 3.8 or later is required. Installation also installs NumPy. Use an active virtual environment if you keep project dependencies separate.

```shell
python -m pip install .
reaxff-ice --version
reaxff-ice --lammpstrj examples/ice.lammpstrj --bonds examples/bonds.reax --type-map examples/atom_types.csv --output-prefix results/demo
```

Open `results/demo_surface_analysis.csv`. In the two illustrative frames, carbon atom 3001 is isolated at timestep 0 and belongs to CO at timestep 100. The other fragment changes from H₂O to H₂. The coordinates and charges in this example are constructed for checking the file formats and installation. They are unsuitable for estimating reaction yields.

If you already have Python and NumPy, you can run `python enhanced_md_analyzer_complete.py` with the same arguments. Run `reaxff-ice --help` or `reaxff-ensemble --help` to see all options.

### Try the machine-learning workflow

Export the four example fragments and create a reference-label sheet with the base installation.

```shell
reaxff-ice --lammpstrj examples/ice.lammpstrj --bonds examples/bonds.reax --type-map examples/atom_types.csv --trajectory-id demo --ml-features --output-prefix results/demo
reaxff-ml labels --features results/demo_ml_features.csv --out results/labels.csv
```

Open `results/labels.csv` to see how each assignment is keyed to its trajectory, timestep and atom IDs. To train or apply a classifier, install the optional dependency with `python -m pip install ".[ml]"`. Training requires independent reference assignments from multiple trajectories. This release includes the training and scoring code. [ML training and scoring guide](docs/machine-learning.md)

## Analyze your own trajectory

| Argument | Input |
| --- | --- |
| `--lammpstrj` | LAMMPS custom dump with atom IDs, types and Cartesian coordinates in ångströms (`id type x y z`). Include `q` for atomic partial charges. |
| `--bonds` | Text output from `fix reaxff/bonds` at the timesteps you want to analyze. Atom IDs must match the trajectory. |
| `--type-map` | CSV mapping the numeric LAMMPS atom types in **your** system to elements. The example has the header `type,element` and assigns 1 to C, 2 to O and 3 to H. |
| `--output-prefix` | Prefix for output files, for example `results/run01`. The command creates the output directory. Use a different prefix for each analysis you want to keep. |

The default bond-order cutoff is 0.30. Repeat `--pair-thresholds` for pair-specific cutoffs. The original ice ensemble used `--pair-thresholds H-O=0.30 --pair-thresholds C-O=0.70`. The per-trajectory command above uses the defaults. Write bonds often enough to capture the cutoffs of interest. [LAMMPS bond output format](https://docs.lammps.org/fix_reaxff_bonds.html)

| Output suffix | Contents |
| --- | --- |
| `_surface_analysis.csv` | One row per fragment and timestep, including its constituent atom IDs, classification, summed atomic charge and location. |
| `_surface_evolution.csv` | Counts of each formula and classification at the surface, in the bulk and at the interface over time. |
| `_interface_summary.txt` | Surface positions and density-profile settings. |
| `_charge_balance.csv` | Total saved charge at each timestep, counts by source, and the largest difference between dump and bond-file charges. |
| `_charge_comparison.csv` | With LUNAR enabled, per-atom ReaxFF and neutral Gasteiger charges, hybridization, reference status and centered differences. |
| `_ml_features.csv` | With `--ml-features` or `--ml-model`, one row per fragment and sampled timestep with composition, charge, bond orders and changes since the previous frame. |
| `_ml_predictions.csv` | With `--ml-model`, the model probabilities, review status, suggested label when eligible, and model fingerprint. |

## Compare charges with LUNAR

Clone LUNAR separately. From the analysis source directory, run the following commands. The checkout below pins the upstream revision used for the integration tests.

```shell
git clone https://github.com/CMMRLab/LUNAR.git ../LUNAR
git -C ../LUNAR checkout 97e68f8822c08854b255098cd2404572d9996a93
reaxff-ice --lammpstrj examples/ice.lammpstrj --bonds examples/bonds.reax --type-map examples/atom_types.csv --output-prefix results/charge --lunar-dir ../LUNAR --charge-atom-id 3001
```

In `results/charge_charge_comparison.csv`, atom 3001 has status `isolated_atom` at timestep 0. At timestep 100 the two CO rows have status `ok_CO_template`. The carbon's example ReaxFF charge is +0.20 e and its neutral-reference Gasteiger charge is approximately +0.221 e. Omit `--charge-atom-id` to compare every fragment. Omit both charge options to run without LUNAR.

The neutral reference sums to zero by construction. To compare charge distributions, `centered_delta_e` removes the mean from each fragment's atomic charges before taking the difference (ReaxFF minus Gasteiger). `fragment_centered_rms_e` is the root mean square of those differences. Inspect `reference_status` when a value is blank. The adapter handles trees, single-ring fragments and explicit CO and H₂ diatomic templates in orthorhombic cells. It reports unsupported geometries, topologies and atom types in the CSV. Candidate charge and radical labels require independent electronic-structure evidence for formal charge or spin assignments.

### Changes since v1.0

- Finite dump charges take priority. Missing charges can be recovered from the bond file by timestep and atom ID. If any charge is still missing, the fragment net charge stays blank and its class is ambiguous.
- The analyzer matches frame and atom records, streams trajectories, and follows the same atom IDs and accepted bonds over a seven-observation classification history. Splitting, rebonding or missing charges restart the history.
- For CHO fragments, the accepted bonds distinguish H–C–O from H–O–C. Reprocess all trajectories with one version when comparing classification counts between ensembles.

Run `python -m unittest -v test_charge_analysis` from the source directory. For the two upstream integration tests, set `LUNAR_DIR` to the checkout first. In Bash use `export LUNAR_DIR=../LUNAR`. In PowerShell use `$env:LUNAR_DIR = (Resolve-Path ../LUNAR).Path`.

The neutral reference uses the Gasteiger–Marsili method as implemented by Kemppainen and colleagues in LUNAR. The upstream implementation and its parameter table are obtained separately. [Gasteiger and Marsili (1980)](https://doi.org/10.1016/0040-4020(80)80168-2) · [Kemppainen et al. (2024)](https://doi.org/10.1021/acs.jcim.4c00730) · [LUNAR source](https://github.com/CMMRLab/LUNAR)

## Analyze an ensemble

The Bash runner handles the 1, 5 and 10 eV directory layout. Each energy directory contains runs numbered from 1, for example `1ev/1`, `5ev/1` and `10ev/1`. The runner also recognizes `1eV`, `5eV`, `10eV` and the historical layout with 10 eV run directories directly below the data root. In each run, use `collision_reax_<run>.lammpstrj` and `bond_order_<run>.out`, or the energy-qualified names recognized by the runner. Put `atom_types.csv` in the run, energy or root directory.

```bash
ROOT=/path/to/Collision_SIM PROJECTILE_ID=3001 EXPECTED_RUNS=30 bash run_1eV_5eV_10eV_30trj_species_analysis.sh --rerun-all
```

The runner defaults to the current working directory for `ROOT`. Override `ROOT1`, `ROOT5` or `ROOT10` to point to other energy directories. Set `PYTHON` to select a Python interpreter. With no mode flag, the runner summarizes existing per-run results. Use `--rerun-missing` to calculate missing results or `--rerun-1eV`, `--rerun-5eV` or `--rerun-10eV` to recalculate one energy. The rerun modes write `analysis_<run>*` in each input run directory. The final ensemble tables and `ensemble_species_report.md` go into `$ROOT/energy_species_ensemble_1eV_5eV_10eV_30trj/` by default. Set `OUTDIR` to change the ensemble output directory.

For a charge comparison across all runs, set `LUNAR_DIR` and use `--charge-audit`. This mode writes per-run results under `$ROOT/energy_species_charge_audit/runs/` by default. The combined summary includes the last observed projectile charge and comparison status. The seven-observation fragment history is separate from the ensemble's final five-frame branching assignment.

Use `--ml-features` to export training descriptors across the ensemble. Set `TRAJECTORY_PREFIX` to a distinct name for each ensemble you plan to combine. The default output directory is `$ROOT/energy_species_ml_features/`. Its manifest lists the feature file for each trajectory.

For other energy sets or Windows users without Bash, run the Python analyzer for each trajectory and use `reaxff-ensemble` with a CSV manifest. The required header is `energy,run,surface_csv,evolution_csv`. Give numeric energy labels such as `3eV`, run numbers starting at 1, and absolute file paths or paths relative to your working directory. The bundled one-run manifest points to the quick-start results. Run the following from the source directory.

```shell
reaxff-ensemble --manifest examples/manifest.csv --outdir results/ensemble --expected-runs 1 --projectile-id 3001 --tail-frames 1 --allow-incomplete
```

The example uses `--allow-incomplete` to summarize one energy. Its `trajectory_summary.csv` assigns atom 3001 to CO in the final frame. Cross-energy tables have headers only. For a production ensemble, use the real projectile atom ID and run count. The default branching assignment uses the modal state over the last five analyzed frames.

## License

The ReaxFF ice analysis code is available under the [MIT License](LICENSE).
The optional LUNAR checkout retains its [upstream license](https://github.com/CMMRLab/LUNAR/blob/main/LICENSE).
