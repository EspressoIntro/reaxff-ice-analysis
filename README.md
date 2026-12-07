# ReaxFF ice analysis · v1.0

Reconstruct fragments from LAMMPS/ReaxFF trajectories of ion impacts on ice. The analyzer records atom IDs, molecular formulas, candidate ion and radical classes, and the location of each fragment relative to the ice surface. The ensemble tool follows a projectile carbon atom and summarizes product branching and water loss by collision energy.

Version 1.0 is the baseline for the original C⁺ impact analysis at 1, 5 and 10 eV. The per-trajectory analyzer also accepts other impact energies.

[Download v1.0 source](https://github.com/EspressoIntro/reaxff-ice-analysis/archive/refs/heads/release/v1.0.zip)

## First run

Download the source archive for this version and extract it, or clone the repository. Open a terminal in the folder containing `pyproject.toml`. The Python commands below work in PowerShell, macOS terminals and Linux shells. Python 3.8 or later is required. Installation also installs NumPy. Use an active virtual environment if you keep project dependencies separate.

```shell
python -m pip install .
reaxff-ice --version
reaxff-ice --lammpstrj examples/ice.lammpstrj --bonds examples/bonds.reax --type-map examples/atom_types.csv --output-prefix results/demo
```

Open `results/demo_surface_analysis.csv`. In the two illustrative frames, carbon atom 3001 is isolated at timestep 0 and belongs to CO at timestep 100. The other fragment changes from H₂O to H₂. The coordinates and charges in this example are constructed for checking the file formats and installation. They are unsuitable for estimating reaction yields.

If you already have Python and NumPy, you can run `python enhanced_md_analyzer_complete.py` with the same arguments. Run `reaxff-ice --help` or `reaxff-ensemble --help` to see all options.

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

### Interpreting v1.0 results

Use a trajectory with a finite `q` column and a matching bond file. This historical version assigns 0.0 when the dump lacks `q` and treats absent bond frames as empty connectivity. Its temporal classification history groups observations by composition and rounded charge. These behaviors matter when reproducing earlier runs. ReaxFF partial charges and valence rules provide candidate ion and radical labels. Confirm formal charge or spin with independent electronic-structure evidence.

## Analyze an ensemble

The Bash runner handles the 1, 5 and 10 eV directory layout. Each energy directory contains runs numbered from 1, for example `1ev/1`, `5ev/1` and `10ev/1`. The runner also recognizes `1eV`, `5eV`, `10eV` and the historical layout with 10 eV run directories directly below the data root. In each run, use `collision_reax_<run>.lammpstrj` and `bond_order_<run>.out`, or the energy-qualified names recognized by the runner. Put `atom_types.csv` in the run, energy or root directory.

```bash
ROOT=/path/to/Collision_SIM PROJECTILE_ID=3001 EXPECTED_RUNS=30 bash run_1eV_5eV_10eV_30trj_species_analysis.sh --rerun-all
```

The runner defaults to the current working directory for `ROOT`. Override `ROOT1`, `ROOT5` or `ROOT10` to point to other energy directories. Set `PYTHON` to select a Python interpreter. With no mode flag, the runner summarizes existing per-run results. Use `--rerun-missing` to calculate missing results or `--rerun-1eV`, `--rerun-5eV` or `--rerun-10eV` to recalculate one energy. The rerun modes write `analysis_<run>*` in each input run directory. The final ensemble tables and `ensemble_species_report.md` go into `$ROOT/energy_species_ensemble_1eV_5eV_10eV_30trj/` by default. Set `OUTDIR` to change the ensemble output directory.

For other energy sets or Windows users without Bash, run the Python analyzer for each trajectory and use `reaxff-ensemble` with a CSV manifest. The required header is `energy,run,surface_csv,evolution_csv`. Give numeric energy labels such as `3eV`, run numbers starting at 1, and absolute file paths or paths relative to your working directory. The bundled one-run manifest points to the quick-start results. Run the following from the source directory.

```shell
reaxff-ensemble --manifest examples/manifest.csv --outdir results/ensemble --expected-runs 1 --projectile-id 3001 --tail-frames 1 --allow-incomplete
```

The example uses `--allow-incomplete` to summarize one energy. Its `trajectory_summary.csv` assigns atom 3001 to CO in the final frame. Cross-energy tables have headers only. For a production ensemble, use the real projectile atom ID and run count. The default branching assignment uses the modal state over the last five analyzed frames.

## License

The ReaxFF ice analysis code is available under the [MIT License](LICENSE).
