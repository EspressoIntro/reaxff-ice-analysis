#!/usr/bin/env bash
set -euo pipefail

# Complete ensemble analysis for 30 trajectories at each of 1, 5, and 10 eV.
#
# Default directory layout under ROOT:
#   1 eV : ROOT/1ev/1 ... ROOT/1ev/30
#   5 eV : ROOT/5ev/1 ... ROOT/5ev/30
#   10 eV: ROOT/1     ... ROOT/30
#
# The roots can be overridden explicitly:
#   ROOT1=/path/to/1ev ROOT5=/path/to/5ev ROOT10=/path/to/10ev ./script --rerun-all
#
# Modes:
#   no option       summarize all existing outputs
#   --rerun-missing regenerate only missing/empty analyzer outputs, then summarize
#   --rerun-1eV     regenerate all thirty 1 eV outputs; reuse existing 5/10 eV outputs
#   --rerun-5eV     regenerate all thirty 5 eV outputs
#   --rerun-10eV    regenerate all thirty 10 eV outputs
#   --rerun-all     regenerate all 90 analyzer outputs with one analyzer/settings set
#   --ml-features   export fragment descriptors for each trajectory and write a manifest

ROOT="${ROOT:-$PWD}"
PYTHON="${PYTHON:-python3}"
EXPECTED_RUNS="${EXPECTED_RUNS:-30}"
PROJECTILE_ID="${PROJECTILE_ID:-3001}"
TAIL_FRAMES="${TAIL_FRAMES:-5}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ANALYZER="${SCRIPT_DIR}/enhanced_md_analyzer_complete.py"
SUMMARIZER="${SCRIPT_DIR}/summarize_energy_ensembles.py"
MODE="existing"
RERUN_ENERGY=""

case "${1:-}" in
    -h|--help)
        echo "Usage: $0 [--charge-audit|--ml-features|--rerun-missing|--rerun-1eV|--rerun-5eV|--rerun-10eV|--rerun-all]"
        echo "Set ROOT to the ensemble directory, EXPECTED_RUNS to the number of runs at each energy, and PROJECTILE_ID to the incoming carbon atom ID."
        echo "For --ml-features, set TRAJECTORY_PREFIX to distinguish independent ensembles."
        exit 0
        ;;
    --version) echo "1.2"; exit 0 ;;
    "") ;;
    --charge-audit) MODE="audit" ;;
    --ml-features) MODE="ml" ;;
    --rerun-missing) MODE="missing" ;;
    --rerun-1eV) MODE="one_energy"; RERUN_ENERGY="1eV" ;;
    --rerun-5eV) MODE="one_energy"; RERUN_ENERGY="5eV" ;;
    --rerun-10eV) MODE="one_energy"; RERUN_ENERGY="10eV" ;;
    --rerun-all) MODE="all" ;;
    *)
        echo "Usage: $0 [--charge-audit|--ml-features|--rerun-missing|--rerun-1eV|--rerun-5eV|--rerun-10eV|--rerun-all]" >&2
        exit 2
        ;;
esac

if [[ "${MODE}" == "audit" ]]; then
    : "${LUNAR_DIR:?Set LUNAR_DIR to your LUNAR checkout}"
    OUTDIR="${OUTDIR:-${ROOT}/energy_species_charge_audit}"
elif [[ "${MODE}" == "ml" ]]; then
    OUTDIR="${OUTDIR:-${ROOT}/energy_species_ml_features}"
else
    OUTDIR="${OUTDIR:-${ROOT}/energy_species_ensemble_1eV_5eV_10eV_30trj}"
fi

checksum() {
    if command -v sha256sum >/dev/null; then
        sha256sum "$@"
    else
        shasum -a 256 "$@"
    fi
}

write_manifest_row() {
    local value separator=''
    for value in "$@"; do
        printf '%s"%s"' "$separator" "${value//\"/\"\"}"
        separator=,
    done
    printf '\n'
}

choose_existing_dir() {
    local candidate
    for candidate in "$@"; do
        if [[ -d "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    printf '%s\n' "$1"
}

# Environment overrides have priority. Otherwise, accept common case variants.
ROOT1="${ROOT1:-$(choose_existing_dir "${ROOT}/1ev" "${ROOT}/1eV" "${ROOT}/1EV" "${ROOT}/1_eV")}"
ROOT5="${ROOT5:-$(choose_existing_dir "${ROOT}/5ev" "${ROOT}/5eV" "${ROOT}/5EV" "${ROOT}/5_eV")}"
# Preserve the historical layout in which 10 eV runs are directly under ROOT,
# but prefer a dedicated 10ev directory when it exists.
ROOT10="${ROOT10:-$(choose_existing_dir "${ROOT}/10ev" "${ROOT}/10eV" "${ROOT}/10EV" "${ROOT}")}"

for item in "ANALYZER:${ANALYZER}" "SUMMARIZER:${SUMMARIZER}" "1eV root:${ROOT1}" "5eV root:${ROOT5}" "10eV root:${ROOT10}"; do
    label="${item%%:*}"; path="${item#*:}"
    if [[ "${label}" == "ANALYZER" || "${label}" == "SUMMARIZER" ]]; then
        [[ -s "${path}" ]] || { echo "Missing ${label}: ${path}" >&2; exit 1; }
    else
        [[ -d "${path}" ]] || { echo "Missing ${label}: ${path}" >&2; exit 1; }
    fi
done

mkdir -p "${OUTDIR}/logs"
MANIFEST="${OUTDIR}/analysis_manifest.csv"
MISSING="${OUTDIR}/missing_or_empty_outputs.txt"
: > "${MISSING}"

COMMON_ARGS=(
    --stride 1
    --bond-threshold 0.30
    --pair-thresholds H-O=0.30
    --pair-thresholds C-O=0.70
    --monolayer-thickness 3.5
    --surface-layers 4
    --density-bins 100
    --interface-threshold 0.30
)

if [[ "${MODE}" == "audit" ]]; then
    COMMON_ARGS+=(--lunar-dir "${LUNAR_DIR}" --charge-atom-id "${PROJECTILE_ID}")
fi

first_nonempty_file() {
    local candidate
    for candidate in "$@"; do
        if [[ -s "${candidate}" ]]; then
            printf '%s\n' "${candidate}"
            return 0
        fi
    done
    # Return the first candidate so the subsequent error is explicit.
    printf '%s\n' "$1"
}

run_analyzer() {
    local energy="$1" run="$2" traj="$3" bonds="$4" type_map="$5" prefix="$6" log_file="$7"
    local -a run_args=("${COMMON_ARGS[@]}")
    if [[ "${MODE}" == "ml" ]]; then
        run_args+=(--ml-features --trajectory-id "${TRAJECTORY_PREFIX:+${TRAJECTORY_PREFIX}-}${energy}-run${run}")
    fi
    local f
    for f in "${traj}" "${bonds}" "${type_map}"; do
        if [[ ! -s "${f}" ]]; then
            echo "Missing raw input for ${energy} run ${run}: ${f}" >&2
            return 1
        fi
    done
    echo "[RUN] ${energy} run $(printf '%02d' "${run}")"
    "${PYTHON}" "${ANALYZER}" \
        --lammpstrj "${traj}" \
        --bonds "${bonds}" \
        --type-map "${type_map}" \
        --output-prefix "${prefix}" \
        "${run_args[@]}" \
        > "${log_file}" 2>&1
}

if [[ "${MODE}" == "audit" ]]; then
    printf 'energy,run,surface_csv,evolution_csv,charge_comparison_csv\n' > "${MANIFEST}"
elif [[ "${MODE}" == "ml" ]]; then
    printf 'energy,run,surface_csv,evolution_csv,ml_features_csv\n' > "${MANIFEST}"
else
    printf 'energy,run,surface_csv,evolution_csv\n' > "${MANIFEST}"
fi

for energy in 1eV 5eV 10eV; do
    case "${energy}" in
        1eV) energy_root="${ROOT1}" ;;
        5eV) energy_root="${ROOT5}" ;;
        10eV) energy_root="${ROOT10}" ;;
    esac

    for run in $(seq 1 "${EXPECTED_RUNS}"); do
        run_dir="${energy_root}/${run}"
        if [[ ! -d "${run_dir}" ]]; then
            printf '%s run %02d: missing run directory %s\n' "${energy}" "${run}" "${run_dir}" >> "${MISSING}"
            # Still add canonical paths to the manifest for transparent diagnostics.
        fi

        case "${energy}" in
            1eV)
                traj="$(first_nonempty_file \
                    "${run_dir}/collision_reax_1ev_${run}.lammpstrj" \
                    "${run_dir}/collision_reax_1eV_${run}.lammpstrj" \
                    "${run_dir}/collision_reax_${run}.lammpstrj")"
                bonds="$(first_nonempty_file \
                    "${run_dir}/bond_order_1ev_${run}.out" \
                    "${run_dir}/bond_order_1eV_${run}.out" \
                    "${run_dir}/bond_order_${run}.out")"
                ;;
            5eV)
                traj="$(first_nonempty_file \
                    "${run_dir}/collision_reax_5ev_${run}.lammpstrj" \
                    "${run_dir}/collision_reax_5eV_${run}.lammpstrj" \
                    "${run_dir}/collision_reax_${run}.lammpstrj")"
                bonds="$(first_nonempty_file \
                    "${run_dir}/bond_order_5ev_${run}.out" \
                    "${run_dir}/bond_order_5eV_${run}.out" \
                    "${run_dir}/bond_order_${run}.out")"
                ;;
            10eV)
                traj="$(first_nonempty_file \
                    "${run_dir}/collision_reax_${run}.lammpstrj" \
                    "${run_dir}/collision_reax_10ev_${run}.lammpstrj" \
                    "${run_dir}/collision_reax_10eV_${run}.lammpstrj")"
                bonds="$(first_nonempty_file \
                    "${run_dir}/bond_order_${run}.out" \
                    "${run_dir}/bond_order_10ev_${run}.out" \
                    "${run_dir}/bond_order_10eV_${run}.out")"
                ;;
        esac

        type_map="$(first_nonempty_file "${run_dir}/atom_types.csv" "${energy_root}/atom_types.csv" "${ROOT}/atom_types.csv")"
        prefix="${run_dir}/analysis_${run}"
        surface="$(first_nonempty_file \
            "${prefix}_surface_analysis.csv" \
            "${run_dir}/analysis_${energy}_run${run}_surface_analysis.csv" \
            "${run_dir}/analysis_${energy}_${run}_surface_analysis.csv")"
        evolution="$(first_nonempty_file \
            "${prefix}_surface_evolution.csv" \
            "${run_dir}/analysis_${energy}_run${run}_surface_evolution.csv" \
            "${run_dir}/analysis_${energy}_${run}_surface_evolution.csv")"

        rerun=0
        if [[ "${MODE}" == "all" || "${MODE}" == "audit" || "${MODE}" == "ml" ]]; then
            rerun=1
        elif [[ "${MODE}" == "one_energy" && "${energy}" == "${RERUN_ENERGY}" ]]; then
            rerun=1
        elif [[ "${MODE}" == "missing" && ( ! -s "${surface}" || ! -s "${evolution}" ) ]]; then
            rerun=1
        fi

        if [[ "${rerun}" -eq 1 ]]; then
            if [[ "${MODE}" == "audit" || "${MODE}" == "ml" ]]; then
                mkdir -p "${OUTDIR}/runs/${energy}/${run}"
                prefix="${OUTDIR}/runs/${energy}/${run}/analysis_${run}"
            else
                prefix="${run_dir}/analysis_${run}"
            fi
            surface="${prefix}_surface_analysis.csv"
            evolution="${prefix}_surface_evolution.csv"
            run_analyzer "${energy}" "${run}" "${traj}" "${bonds}" "${type_map}" "${prefix}" \
                "${OUTDIR}/logs/analyzer_${energy}_run$(printf '%02d' "${run}").log"
        fi

        if [[ ! -s "${surface}" || ! -s "${evolution}" ]]; then
            printf '%s run %02d: surface=%s evolution=%s\n' \
                "${energy}" "${run}" "${surface}" "${evolution}" >> "${MISSING}"
        fi
        if [[ "${MODE}" == "audit" ]]; then
            write_manifest_row "${energy}" "${run}" "${surface}" "${evolution}" \
                "${prefix}_charge_comparison.csv" >> "${MANIFEST}"
        elif [[ "${MODE}" == "ml" ]]; then
            write_manifest_row "${energy}" "${run}" "${surface}" "${evolution}" \
                "${prefix}_ml_features.csv" >> "${MANIFEST}"
        else
            write_manifest_row "${energy}" "${run}" "${surface}" "${evolution}" >> "${MANIFEST}"
        fi
    done
done

if [[ -s "${MISSING}" ]]; then
    echo "The 1/5/10 eV analysis is incomplete. Missing inputs or analyzer outputs:" >&2
    cat "${MISSING}" >&2
    echo >&2
    echo "Confirm the 1 eV root/file names, then rerun with ROOT1=/correct/path if necessary." >&2
    exit 1
fi

{
    echo "Canonical analyzer: ${ANALYZER}"
    checksum "${ANALYZER}" "${SCRIPT_DIR}/reaxff_frames.py" "${SCRIPT_DIR}/lunar_reference.py"
    if [[ "${MODE}" == "audit" ]]; then
        checksum "${LUNAR_DIR}/src/atom_typing/hybridization.py" \
                  "${LUNAR_DIR}/src/atom_typing/Gasteiger/Gasteiger_algorithm.py" \
                  "${LUNAR_DIR}/src/atom_typing/Gasteiger/read_parameters.py" \
                  "${LUNAR_DIR}/frc_files/Gasteiger_parameters.txt"
    elif [[ "${MODE}" == "ml" ]]; then
        checksum "${SCRIPT_DIR}/ml_features.py"
        echo "TRAJECTORY_PREFIX=${TRAJECTORY_PREFIX:-}"
    fi
    echo "Summarizer: ${SUMMARIZER}"
    checksum "${SUMMARIZER}"
    echo "ROOT1=${ROOT1}"
    echo "ROOT5=${ROOT5}"
    echo "ROOT10=${ROOT10}"
    printf 'Analyzer arguments:'; printf ' %q' "${COMMON_ARGS[@]}"; echo
} > "${OUTDIR}/analysis_provenance_sha256.txt"

"${PYTHON}" "${SUMMARIZER}" \
    --manifest "${MANIFEST}" \
    --outdir "${OUTDIR}" \
    --expected-runs "${EXPECTED_RUNS}" \
    --projectile-id "${PROJECTILE_ID}" \
    --tail-frames "${TAIL_FRAMES}"

echo
echo "Complete ${EXPECTED_RUNS} + ${EXPECTED_RUNS} + ${EXPECTED_RUNS} ensemble analysis finished."
echo "Main report: ${OUTDIR}/ensemble_species_report.md"
echo "Per-trajectory table: ${OUTDIR}/trajectory_summary.csv"
echo "Formula branching: ${OUTDIR}/projectile_formula_branching_by_energy.csv"
echo "Formula/class branching: ${OUTDIR}/projectile_channel_branching_by_energy.csv"
echo "All-species ensemble inventory: ${OUTDIR}/species_inventory_ensemble.csv"
echo "Carbon-species ensemble inventory: ${OUTDIR}/carbon_species_inventory_ensemble.csv"
echo "H2O ensemble summary: ${OUTDIR}/H2O_dissociation_ensemble.csv"
echo "H2O energy trends: ${OUTDIR}/H2O_energy_trends.csv"
