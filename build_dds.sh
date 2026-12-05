#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
bash setup_upstream.sh
source_dir="$PWD/runs/dds-source"
patch="$PWD/patches/g1-dds.patch"
if [[ ! -e "$source_dir" ]]; then
    git clone --no-local "$PWD/unitree_rl_mjlab" "$source_dir"
    git -C "$source_dir" checkout --detach "$(git -C unitree_rl_mjlab rev-parse HEAD)"
fi
if [[ "$(git -C "$source_dir" rev-parse --show-toplevel)" != "$source_dir" ||
      "$(git -C "$source_dir" rev-parse HEAD)" != "$(git -C unitree_rl_mjlab rev-parse HEAD)" ]]; then
    printf 'Expected the pinned upstream checkout at %s\n' "$source_dir" >&2
    exit 1
fi
if ! git -C "$source_dir" apply --reverse --check "$patch"; then
    git -C "$source_dir" apply "$patch"
fi
mkdir -p "$source_dir/config"
cp configs/dds/* "$source_dir/config/"
for pair in '30049 g1-040-two-gears' '36545 g1-040-36545'; do
    read -r model policy <<< "$pair"
    policy_dir="$source_dir/policy/$policy"
    mkdir -p "$policy_dir/exported" "$policy_dir/params"
    ln -sfn "$PWD/models/model_$model.onnx" "$policy_dir/exported/policy.onnx"
    cp "policy-configs/model_$model.yaml" "$policy_dir/params/deploy.yaml"
done
cmake -S "$source_dir/simulate" -B "$source_dir/build/sim" -DCMAKE_BUILD_RPATH=/usr/local/lib
cmake -S "$source_dir/deploy/robots/g1" -B "$source_dir/build/ctrl" -DCMAKE_BUILD_TYPE=Release -DCMAKE_BUILD_RPATH=/usr/local/lib
cmake --build "$source_dir/build/sim" --target unitree_mujoco -j"${G1_BUILD_JOBS:-2}"
cmake --build "$source_dir/build/ctrl" --target g1_ctrl -j"${G1_BUILD_JOBS:-2}"
