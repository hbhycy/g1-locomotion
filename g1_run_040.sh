#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
stage=${1:-A}
case "$stage" in A|B|C|joint) ;; *) echo "Expected stage A, B, C or joint" >&2; exit 2 ;; esac
python=${G1_PYTHON:-"$root/.venv/bin/python"}
[[ -x "$python" ]] || { echo 'Set G1_PYTHON to the absolute Python path of the working G1 environment' >&2; exit 1; }
cd "$root/unitree_rl_mjlab"
if [[ "$stage" == A && -z ${CHECKPOINT:-} ]]; then
  CHECKPOINT=logs/rsl_rl/g1_velocity/2026-11-25_17-18-32_g1-039-s42-20261125-171821-F7McIj-longitudinal/model_21590.pt
fi
: "${CHECKPOINT:?Set CHECKPOINT to the accepted previous stage model under this project}"
envs=${NUM_ENVS:-4096}
updates=${PPO_UPDATES:-2400}
[[ "$envs" =~ ^[1-9][0-9]*$ && "$updates" =~ ^[1-9][0-9]*$ ]] || exit 2
mkdir -p "$root/evidence"
report=$(mktemp -d "$root/evidence/g1-040${stage}-XXXXXXXX")
export PYTHONPATH="$root:$PWD${PYTHONPATH:+:$PYTHONPATH}"
speed_low=-0.80
speed_high=0.80
extra=()
if [[ ${TWO_GEARS:-0} == 1 ]]; then
  speed_low=-1.0
  speed_high=1.0
  extra+=(--two-gears)
fi
if [[ ${FOCUS_REVERSE_SPEED:-0} == 1 ]]; then extra+=(--focus-reverse-speed); fi
if [[ -n ${STEPS_PER_ENV:-} ]]; then extra+=(--steps-per-env "$STEPS_PER_ENV"); fi
if [[ -n ${MINI_BATCHES:-} ]]; then extra+=(--mini-batches "$MINI_BATCHES"); fi
if [[ -n ${YAW_COMMAND_SCALE:-} ]]; then extra+=(--yaw-command-observation-scale "$YAW_COMMAND_SCALE"); fi
if [[ -n ${LEARNING_RATE:-} ]]; then extra+=(--learning-rate "$LEARNING_RATE"); fi
if [[ -n ${STEP_SUPPORT_WEIGHT:-} ]]; then extra+=(--step-support-weight "$STEP_SUPPORT_WEIGHT"); fi
if [[ -n ${STEP_DRIFT_WEIGHT:-} ]]; then extra+=(--step-drift-weight "$STEP_DRIFT_WEIGHT"); fi
if [[ -n ${FAST_YAW_MULTIPLIER:-} ]]; then extra+=(--fast-yaw-multiplier "$FAST_YAW_MULTIPLIER"); fi
if [[ -n ${ENTROPY_COEF:-} ]]; then extra+=(--entropy-coef "$ENTROPY_COEF"); fi
if [[ ${SIM2REAL_READY:-0} == 1 ]]; then
  extra+=(--sim2real-ready)
  if [[ -n ${OBSERVATION_DELAY_MAX:-} ]]; then extra+=(--observation-delay-max "$OBSERVATION_DELAY_MAX"); fi
  if [[ -n ${ACTUATOR_DELAY_MAX:-} ]]; then extra+=(--actuator-delay-max "$ACTUATOR_DELAY_MAX"); fi
fi
"$python" -u -m g1_train_exploration --g1-040-stage "$stage" \
  --initial-std 0.3 --bidirectional-speed-band --speed-low "$speed_low" --speed-high "$speed_high" \
  --standing-fraction 0.15 --stand-still-velocity-weight 4.0 --load-transfer-gait --swing-clearance \
  --angular-tracking-weight 2.0 --yaw-rate-penalty 2.0 --linear-tracking-weight 1.0 \
  --arm-action-rate-penalty 0.20 --stance-width-weight "${STANCE_WEIGHT:-0.5}" \
  --iterations "$updates" --num-envs "$envs" --seed "${SEED:-42}" \
  "${extra[@]}" --run-name "${report##*/}" --resume-checkpoint "$CHECKPOINT" 2>&1 | tee "$report/train.log"
