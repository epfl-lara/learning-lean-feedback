#!/usr/bin/env bash
# Install elan (if missing) and pre-build the Lean + Mathlib projects that the
# scripts in this repository open through lean-interact (TempRequireProject).
#
# Usage:
#   bash scripts/setup_lean.sh                 # Lean v4.15.0 (training data, benchmark, GRPO)
#   bash scripts/setup_lean.sh v4.15.0 v4.9.0-rc1  # also the Lean version comparison
#
# Run it once per machine before training or evaluation, so that the first GRPO
# step or evaluation job does not spend its time downloading and building Mathlib.
# lean-interact caches the projects in its own cache directory (see its
# documentation for how to move or clear it).
set -euo pipefail

if [[ $# -gt 0 ]]; then
    VERSIONS=("$@")
else
    VERSIONS=(v4.15.0)
fi

if ! command -v lake >/dev/null 2>&1; then
    if [[ -x "${HOME}/.elan/bin/lake" ]]; then
        export PATH="${HOME}/.elan/bin:${PATH}"
    else
        echo "Installing elan (Lean toolchain manager) with lean-interact's installer ..."
        install-lean
        export PATH="${HOME}/.elan/bin:${PATH}"
    fi
fi

python3 - "${VERSIONS[@]}" <<'PY'
import sys

from lean_interact import LeanREPLConfig, TempRequireProject

for version in sys.argv[1:]:
    print(f"Preparing Lean {version} with Mathlib ...", flush=True)
    LeanREPLConfig(project=TempRequireProject(lean_version=version, require="mathlib"), verbose=True)
    print(f"Lean {version} with Mathlib is ready.", flush=True)
PY
