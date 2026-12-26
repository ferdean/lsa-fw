#!/usr/bin/env bash
# Rerun campaign of Ch. 4 (R5): every cylinder result of the thesis, the A2 and A4 checks and the validation tables.
#
# Run from the repository root inside the lsa-fw container, serially:
#     scripts/campaign/run_campaign.sh [stage ...]
# Stages, in the order of "all": baseflow eigen spectrum fields resolvent sensitivity membrane tables figures.
# Finished cases are skipped on a rerun (delete their folder or set FORCE=1 to redo them).
# Meshes: SWEEP_GEOMETRY for sweeps, FIELD_GEOMETRY for the Re 60 fields (decision 9); both can be overridden.
# ASSEMBLE_MODE is the build of base flows and assembly: complex (default, as stated in Ch. 3) or real (August workflow).
set -euo pipefail

SWEEP_GEOMETRY=${SWEEP_GEOMETRY:-config_files/2D/cylinder/geometry.toml}
FIELD_GEOMETRY=${FIELD_GEOMETRY:-config_files/2D/cylinder/geometry_fine.toml}
CASES=${CASES:-cases/cylinder}
FORCE=${FORCE:-0}
ASSEMBLE_MODE=${ASSEMBLE_MODE:-complex}

BASEFLOW_RE=$(seq 2 2 88)
FIELD_BASEFLOW_RE="10 20 30 40"
SWEEP_EIGEN_RE="40 44 45 46 47 48 49 50 55 60 65 70 75 80 85 90"
FIELD_EIGEN_RE="40 44 45 46 47 48 49 50 60"
TOLCHECK_RE=47
FIELD_RE=60
RESOLVENT_RE=40
SENSITIVITY_RE="40 47 60"
SPECTRUM_RE="40 47 50 60"

LOG_DIR="$CASES/logs"
mkdir -p "$LOG_DIR"

stem() { basename "$1" .toml; }
case_dir() { echo "$CASES/$(stem "$1")/re$2"; }

run() {
    local mode=$1 log=$2
    shift 2
    (
        # shellcheck disable=SC1090
        source "/usr/local/bin/dolfinx-${mode}-mode"
        PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" "$@"
    ) 2>&1 | tee -a "$LOG_DIR/$log.log"
}

campaign() { run "$1" "$2" python3 -m scripts.campaign.cylinder "${@:3}"; }

record_environment() {
    {
        echo "# $(date -Iseconds)"
        echo "commit $(git rev-parse HEAD), ASSEMBLE_MODE=$ASSEMBLE_MODE"
        git status --porcelain
        head -n 1 Dockerfile
    } >> "$LOG_DIR/environment.txt"
}

stage_baseflow() {
    # shellcheck disable=SC2086
    campaign "$ASSEMBLE_MODE" baseflow baseflow --geometry "$SWEEP_GEOMETRY" --cases "$CASES" --re $BASEFLOW_RE
    # shellcheck disable=SC2086
    campaign "$ASSEMBLE_MODE" baseflow baseflow --geometry "$FIELD_GEOMETRY" --cases "$CASES" --re $FIELD_BASEFLOW_RE
}

eigen_case() {
    local geometry=$1 re=$2 keep=$3 dir
    dir=$(case_dir "$geometry" "$re")
    if [[ "$FORCE" != 1 && -f "$dir/eigenvalues.csv" ]]; then
        echo "skip eigen $(stem "$geometry") Re $re"
        return
    fi
    campaign "$ASSEMBLE_MODE" "eigen_$(stem "$geometry")" assemble --geometry "$geometry" --cases "$CASES" --re "$re"
    campaign complex "eigen_$(stem "$geometry")" eigen --geometry "$geometry" --cases "$CASES" --re "$re"
    if [[ "$re" == "$TOLCHECK_RE" ]]; then
        campaign complex "eigen_$(stem "$geometry")" tolcheck --geometry "$geometry" --cases "$CASES" --re "$re"
    fi
    if [[ "$keep" != 1 ]]; then
        rm -rf "$dir/matrices"
    fi
}

stage_eigen() {
    for re in $SWEEP_EIGEN_RE; do
        eigen_case "$SWEEP_GEOMETRY" "$re" "$([[ $re == "$RESOLVENT_RE" ]] && echo 1 || echo 0)"
    done
    for re in $FIELD_EIGEN_RE; do
        eigen_case "$FIELD_GEOMETRY" "$re" "$([[ $re == "$FIELD_RE" ]] && echo 1 || echo 0)"
    done
}

stage_spectrum() {
    local dir
    for re in $SPECTRUM_RE; do
        dir=$(case_dir "$SWEEP_GEOMETRY" "$re")
        if [[ "$FORCE" != 1 && -f "$dir/spectrum.csv" ]]; then
            echo "skip spectrum $(stem "$SWEEP_GEOMETRY") Re $re"
            continue
        fi
        campaign complex spectrum spectrum --geometry "$SWEEP_GEOMETRY" --cases "$CASES" --re "$re"
    done
}

stage_fields() {
    local dir
    dir=$(case_dir "$FIELD_GEOMETRY" "$FIELD_RE")
    if [[ ! -d "$dir/matrices" ]]; then
        campaign "$ASSEMBLE_MODE" fields assemble --geometry "$FIELD_GEOMETRY" --cases "$CASES" --re "$FIELD_RE"
    fi
    campaign complex fields fields --geometry "$FIELD_GEOMETRY" --cases "$CASES" --re "$FIELD_RE"
    rm -rf "$dir/matrices"
}

resolvent() {
    local geometry=$1 out=$2
    shift 2
    local dir
    dir=$(case_dir "$geometry" "$RESOLVENT_RE")
    if [[ ! -d "$dir/matrices" ]]; then
        campaign "$ASSEMBLE_MODE" resolvent assemble --geometry "$geometry" --cases "$CASES" --re "$RESOLVENT_RE"
    fi
    run complex resolvent python3 -m solver resolvent \
        --operator "$dir/matrices/A.mtx" --mass "$dir/matrices/M.mtx" --export "$out" "$@"
}

stage_resolvent() {
    local sweep_dir field_dir
    sweep_dir=$(case_dir "$SWEEP_GEOMETRY" "$RESOLVENT_RE")
    field_dir=$(case_dir "$FIELD_GEOMETRY" "$RESOLVENT_RE")
    # B9: equally spaced grid with positive lower bound, spacing 0.01 (the resonance half width is about 0.03).
    resolvent "$SWEEP_GEOMETRY" "$sweep_dir/resolvent" --omega-min 0.05 --omega-max 1.5 --n-omega 146
    # N8: all triplets on a coarse grid, to check whether the near-equal gain pairs are symmetric/antisymmetric.
    resolvent "$SWEEP_GEOMETRY" "$sweep_dir/resolvent_all" --omega-min 0.06 --omega-max 1.5 --n-omega 13 --save-all
    rm -rf "$sweep_dir/matrices"
    # N9: mesh dependence of the peak gain.
    resolvent "$FIELD_GEOMETRY" "$field_dir/resolvent_peak" --omega-min 0.62 --omega-max 0.82 --n-omega 21
    rm -rf "$field_dir/matrices"
}

stage_sensitivity() {
    local dir
    for re in $SENSITIVITY_RE; do
        dir="$CASES/$(stem "$SWEEP_GEOMETRY")/sensitivity/re$re"
        run "$ASSEMBLE_MODE" sensitivity python3 -m scripts.campaign.sensitivity_fd assemble \
            --re "$re" --geometry "$SWEEP_GEOMETRY" --cases "$CASES"
        run complex sensitivity python3 -m scripts.campaign.sensitivity_fd evaluate \
            --re "$re" --geometry "$SWEEP_GEOMETRY" --cases "$CASES"
        find "$dir" -type d -name matrices -prune -exec rm -rf {} +
    done
}

stage_membrane() {
    run complex membrane python3 tests/benchmark/vibrating_membrane.py
}

stage_tables() {
    run complex tables python3 -m scripts.validation.tables --cases "$CASES" \
        --meshes "$(stem "$SWEEP_GEOMETRY")" "$(stem "$FIELD_GEOMETRY")"
}

stage_figures() {
    run complex figures python3 -m scripts.figures.validate --cases "$CASES" \
        --sweep-mesh "$(stem "$SWEEP_GEOMETRY")" --field-mesh "$(stem "$FIELD_GEOMETRY")" --field-re "$FIELD_RE"
    run complex figures python3 -m scripts.figures.mesh_quality "$SWEEP_GEOMETRY" "$FIELD_GEOMETRY"
    run complex figures python3 -m scripts.figures.plotresolvent \
        "$(case_dir "$SWEEP_GEOMETRY" "$RESOLVENT_RE")/resolvent" "$SWEEP_GEOMETRY"
}

main() {
    local stages=("$@")
    if [[ ${#stages[@]} -eq 0 || "${stages[0]}" == all ]]; then
        stages=(baseflow eigen spectrum fields resolvent sensitivity membrane tables figures)
    fi
    rm -rf ~/.cache/fenics
    record_environment
    for stage in "${stages[@]}"; do
        echo "=== $stage $(date -Iseconds)" | tee -a "$LOG_DIR/campaign.log"
        "stage_$stage"
    done
    echo "=== done $(date -Iseconds)" | tee -a "$LOG_DIR/campaign.log"
}

main "$@"
