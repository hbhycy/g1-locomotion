#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target=unitree_rl_mjlab
revision=1425b15f73bd4095f0df53709d7c389c3eb9e790
url=${G1_UPSTREAM_URL:-https://github.com/unitreerobotics/unitree_rl_mjlab.git}
if [[ ! -e "$target" ]]; then
    git clone --no-checkout "$url" "$target"
    git -C "$target" checkout --detach "$revision"
fi
if [[ "$(git -C "$target" rev-parse --show-toplevel)" != "$PWD/$target" ||
      "$(git -C "$target" rev-parse HEAD)" != "$revision" ]]; then
    printf 'Expected %s at %s. Use a separate checkout for this release.\n' "$revision" "$target" >&2
    exit 1
fi
printf 'Unitree RL Mjlab: %s\n' "$revision"
