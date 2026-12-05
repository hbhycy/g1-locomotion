#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=${1:-30049}
mode=${2:-batch}
domain=${G1_SIM_DOMAIN:-92}
source_dir="$PWD/runs/dds-source"
case "$model" in
    30049) policy=g1-040-two-gears ;;
    36545) policy=g1-040-36545 ;;
    *) printf 'Expected model 30049 or 36545\n' >&2; exit 2 ;;
esac
if [[ ! -x "$source_dir/build/sim/unitree_mujoco" || ! -x "$source_dir/build/ctrl/g1_ctrl" ||
      ! -f "$source_dir/config/$policy.yaml" ]]; then
    printf 'Run bash build_dds.sh first\n' >&2; exit 1
fi
test -f "models/model_$model.onnx" || { printf 'Missing models/model_%s.onnx\n' "$model" >&2; exit 1; }
export G1_FAST_SPEED=1 G1_KEYBOARD_MODES=1 G1_KEYBOARD_REVERSE=1 G1_GAMEPAD_REVERSE=1
if [[ -n ${3:-} ]]; then
    mkdir -p "$(dirname "$3")"
    mkdir "$3"
    out=$(realpath "$3")
else
    out=$(mktemp -d "$PWD/runs/dds-$model-XXXXXXXX")
fi
printf 'Output directory: %s\n' "$out"
ctrl_args=()
case "$mode" in
    batch)
        sim_args=(--key-script "$source_dir/config/g1-040-continuous.keys"
          --seconds 45 --trace "$out/sim.csv")
        ctrl_args=(--policy-trace "$out/policy.csv")
        ;;
    keyboard)
        sim_args=(--keyboard --seconds 900)
        ;;
    gamepad)
        sim_args=(--gamepad --seconds 900)
        ;;
    *) printf 'Expected batch, keyboard or gamepad\n' >&2; exit 2 ;;
esac
"$source_dir/build/sim/unitree_mujoco" --config "$source_dir/config/sim.yaml" \
    --network lo --domain_id "$domain" "${sim_args[@]}" >"$out/sim.log" 2>&1 &
sim_pid=$!
"$source_dir/build/ctrl/g1_ctrl" --config "$source_dir/config/$policy.yaml" \
    --network lo --domain-id "$domain" "${ctrl_args[@]}" >"$out/controller.log" 2>&1 &
ctrl_pid=$!
trap 'kill "$sim_pid" "$ctrl_pid" 2>/dev/null || true; wait "$sim_pid" "$ctrl_pid" 2>/dev/null || true' EXIT
trap 'exit 130' INT TERM
wait "$sim_pid" || { cat "$out/sim.log" "$out/controller.log" >&2; exit 1; }
if [[ "$mode" == batch && ( ! -s "$out/sim.csv" || ! -s "$out/policy.csv" ) ]]; then
    cat "$out/sim.log" "$out/controller.log" >&2
    exit 1
fi
