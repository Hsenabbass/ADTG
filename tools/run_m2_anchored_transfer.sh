#!/usr/bin/env bash
# Launch one matched anchored-R comparison per dataset. Run from the repo root.
set -euo pipefail

out=${1:-runs/m2-anchored-transfer-v1}
py=${ADTG_PYTHON:-local_outputs/m1-competitors/.venv-smoke/bin/python}
if [[ "$out" != runs/* || -e "$out" ]]; then
    echo "Choose a new output directory under runs/." >&2
    exit 2
fi
export LOKY_MAX_CPU_COUNT=1
"$py" -B -c 'import sys; from pathlib import Path; assert Path(sys.argv[1]).resolve().is_relative_to(Path("runs").resolve())' "$out"
mkdir -p "$out"

run_dataset() {
    local name=$1 entry=$2
    shift 2
    "$py" -B -u "$entry" fit --output "$out/$name" "$@" &&
        "$py" -B -u "$entry" evaluate --output "$out/$name"
}

run_dataset spedia tools/run_m2_spedia_training_transfer.py --seed 42 \
    --arms ordinary standard-r anchored-r-interaction >"$out/spedia.log" 2>&1 &
spedia_pid=$!
run_dataset theia tools/run_m2_theia_training_transfer.py --seed 42 \
    --r-objective anchored-r-interaction >"$out/theia.log" 2>&1 &
theia_pid=$!
run_dataset atlas tools/run_m2_atlas_training_transfer.py --reuse-m1-controls >"$out/atlas.log" 2>&1 &
atlas_pid=$!

status=0
for job in "spedia:$spedia_pid" "theia:$theia_pid" "atlas:$atlas_pid"; do
    name=${job%%:*}
    if wait "${job#*:}"; then
        echo "$name finished. Results are in $out/$name/results.json."
    else
        echo "$name failed. See $out/$name.log." >&2
        status=1
    fi
done
exit "$status"
