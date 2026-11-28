#!/usr/bin/env bash
set -uo pipefail

out=out/baseline
mkdir -p "$out"

run_tests() {
    local mode=$1
    shift
    (
        source "/usr/local/bin/dolfinx-${mode}-mode"
        rm -rf ~/.cache/fenics
        timeout 3600 python3 -m pytest -q -p no:cacheprovider tests/unit tests/test_config.py "$@" \
            > "$out/pytest_${mode}.txt" 2>&1
        echo "pytest ${mode} (exit $?): $(tail -n 1 "$out/pytest_${mode}.txt")"
    )
}

run_baseline() {
    local mode=$1 stage=$2
    (
        source "/usr/local/bin/dolfinx-${mode}-mode"
        rm -rf ~/.cache/fenics
        PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 tests/benchmark/cylinder_baseline.py "$stage" 2>&1 \
            | tee "$out/cylinder_baseline_${stage}.log"
    )
}

if [[ "${1:-}" != "--skip-tests" ]]; then
    run_tests complex
    run_tests real --deselect tests/unit/FEM/test_operators.py::TestLinearizedAssembler::test_pressure_nullspace
fi
run_baseline real assemble && run_baseline complex eigen
