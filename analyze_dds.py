"""Score the continuous G1-040 keyboard protocol from DDS deployment traces."""

import argparse
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
from scipy.spatial.transform import Rotation
import yaml

from g1_joint_protocols import metrics
from g1_score_gears import passes


HERE = Path(__file__).resolve().parent
MODEL_FILES = {"g1-040-two-gears": "model_30049.onnx", "g1-040-36545": "model_36545.onnx"}
POLICIES = tuple(MODEL_FILES)


def load(path):
    reader = path.open() if path.is_file() else gzip.open(path.with_suffix(path.suffix + ".gz"), "rt")
    with reader as stream:
        header = next(stream)
        rows = stream.readlines()
    if rows and rows[-1].count(",") != header.count(","):
        rows.pop()
    return np.loadtxt(rows, delimiter=",", ndmin=2)


SEQUENCE = (
    ("q", "step", "step"),
    ("space", "stop_after_step", "stop"),
    ("1", "slow_forward", "forward"),
    ("2", "upshift", "upshift"),
    ("c", "fast_right_turn", "turn"),
    ("2", "fast_right_recenter", "single_recenter"),
    ("space", "stop_after_right", "stop"),
    ("4", "fast_backward", "backward"),
    ("space", "stop_after_backward", "stop"),
    ("2", "restart", "restart"),
    ("v", "fast_left_turn", "turn"),
    ("2", "fast_left_recenter", "single_recenter"),
    ("space", "stop_after_left", "stop"),
)
COMMANDS = {
    "q": (0.0, 0.0, True), "space": (0.0, 0.0, False),
    "1": (0.30, 0.0, True), "2": (1.0, 0.0, True),
    "4": (-1.0, 0.0, True), "c": (1.0, -0.25, True), "v": (1.0, 0.25, True),
}
HORIZON_S = 45.0
CONTROL_DT = 0.02


def load_policy(policy):
    document = onnx.load(HERE / "models" / MODEL_FILES[policy])
    metadata = {p.key: p.value for p in document.metadata_props}
    return ReferenceEvaluator(document), float(metadata["yaw_command_input_divisor"])


def read_protocol(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    sequence = []
    for (time, key), (expected, label, gate) in zip(rows, SEQUENCE, strict=True):
        if gate == "turn":
            side = {"c": "right", "v": "left"}[key]
            label = f"fast_{side}_turn"
        elif key != expected:
            raise ValueError(f"{path}: expected {expected!r} at {time} s, saw {key!r}")
        if gate == "single_recenter":
            label = f"fast_{side}_recenter"
        sequence.append((key, label, gate))
    return np.array([float(time) for time, _ in rows]), sequence


def command_edges(ctrl, schedule, yaw_divisor, sequence=SEQUENCE, recenter_limit=0.0):
    expected = np.array([(0.0, 0.0, False), *(COMMANDS[key] for key, _, _ in sequence)])
    phases_active = np.linalg.norm(ctrl[:, 11:13], axis=1) > 0.5
    commands = np.column_stack((ctrl[:, 8], ctrl[:, 10] * yaw_divisor, phases_active))
    time = ctrl[:, 1] / 1000.0
    starts = []
    for (t, end, prior, target, (_, _, gate)) in zip(
        schedule, [*schedule[1:], HORIZON_S], expected[:-1], expected[1:], sequence, strict=True
    ):
        # The joystick bridge filters velocity. Check the first departure and
        # the settled command separately, keeping the ramp inside the score window.
        near_key = (time >= t - 0.050) & (time <= t + 0.050)
        changed = np.abs(target - prior) > 1e-4
        departure = np.any(np.abs(commands[:, changed] - prior[changed]) > 1e-4, axis=1)
        edges = np.flatnonzero(near_key & departure)
        if not edges.size:
            raise ValueError(f"Command {target} did not reach the Actor within 50 ms of {t} s")
        starts.append(time[edges[0]])
        steady = commands[(time >= t + 0.30) & (time < end - 0.050)]
        tolerance = np.array([0.005, 0.005 + (recenter_limit if gate == "single_recenter" else 0.0), 0.005])
        if not steady.size or not np.all(np.abs(steady - target) <= tolerance):
            raise ValueError(f"Actor did not settle to {target} between {t} and {end} s")
    np.testing.assert_allclose(ctrl[:, 9], 0, atol=1e-9)
    start = np.array(starts)
    return start, 1000.0 * (start - schedule)


def physics_samples(model, data, frames):
    feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    xyz = frames[:, 3:6]
    rotation = Rotation.from_quat(frames[:, 6:10], scalar_first=True)
    matrix = rotation.as_matrix()
    heading = np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0])
    xy_velocity = rotation.inv().apply(frames[:, 39:42])[:, :2]
    lateral = np.column_stack((-np.sin(heading), np.cos(heading), np.zeros(len(frames))))
    support_width = []
    for frame, axis in zip(frames, lateral, strict=True):
        data.qpos[:] = frame[3:39]
        data.qvel[:] = frame[39:74]
        mujoco.mj_forward(model, data)
        contacts = model.geom_bodyid[data.contact.geom[:data.ncon]]
        ground = np.any(contacts == 0, axis=1)
        support = [np.any(np.any(contacts == foot, axis=1) & ground) for foot in feet]
        width = (data.xpos[feet[0]] - data.xpos[feet[1]]) @ axis
        support_width.append([data.sensor("imu_gyro").data[2], *support, width])
    return np.column_stack((xyz[:, :2], heading, xy_velocity, support_width))


def recenter_components(samples):
    position = samples[:, :2]
    heading = np.unwrap(samples[:, 2])
    initial_lateral = np.array([-np.sin(heading[0]), np.cos(heading[0])])
    signed_lateral = (position - position[0]) @ initial_lateral
    peak = int(np.argmax(np.abs(signed_lateral)))

    mid_heading = (heading[:peak] + heading[1:peak + 1]) / 2
    forward_axis = np.column_stack((np.cos(mid_heading), np.sin(mid_heading)))
    lateral_axis = np.column_stack((-np.sin(mid_heading), np.cos(mid_heading)))
    increments = np.diff(position[:peak + 1], axis=0)
    forward = np.sum(increments * forward_axis, axis=1)
    lateral = np.sum(increments * lateral_axis, axis=1)
    return {
        "time_of_lateral_peak_s": peak * CONTROL_DT,
        "signed_lateral_at_peak_m": float(signed_lateral[peak]),
        "signed_heading_at_peak_deg": float(np.rad2deg(heading[peak] - heading[0])),
        "heading_component_at_peak_m": float(forward @ (forward_axis @ initial_lateral)),
        "body_lateral_component_at_peak_m": float(lateral @ (lateral_axis @ initial_lateral)),
    }


def audit(run, model, schedule, runner, yaw_divisor, sequence=SEQUENCE, recenter_limit=0.0):
    sim, ctrl = (load(run / name) for name in ("sim.csv", "policy.csv"))
    time = sim[:, 0]
    if time[-1] < HORIZON_S - 0.010 or not np.all(np.diff(time) > 0):
        raise ValueError(f"Incomplete or non-monotone simulation trace in {run}")
    start, delays = command_edges(ctrl, schedule, yaw_divisor, sequence, recenter_limit)
    subset = ctrl[np.linspace(0, len(ctrl) - 1, 64, dtype=int)]
    expected = runner.run(["actions"], {"obs": subset[:, 2:100].astype(np.float32)})[0]
    error = float(np.max(np.abs(expected - subset[:, 100:129])))
    if error > 1e-5:
        raise ValueError(f"Controller actions do not match ONNX in {run}: {error}")
    attitude = Rotation.from_quat(sim[:, 6:10], scalar_first=True).as_matrix()
    tilt = np.rad2deg(np.arccos(attitude[:, 2, 2].clip(-1, 1)))
    falls = np.flatnonzero((sim[:, 5] < 0.45) | (tilt > 70.0))
    first_fall = float(time[falls[0]]) if falls.size else None
    data = mujoco.MjData(model)
    segments = []
    for i, (key, label, gate) in enumerate(sequence):
        vx, yaw, _ = COMMANDS[key]
        nominal_end = schedule[i + 1] if i + 1 < len(schedule) else HORIZON_S
        observed_end = start[i + 1] if i + 1 < len(start) else HORIZON_S
        end = min(start[i] + nominal_end - schedule[i], observed_end)
        sample_times = np.arange(start[i], end - 1e-6, CONTROL_DT)
        indices = np.searchsorted(time, sample_times - 1e-7)
        frames = sim[indices[indices < len(sim)]]
        row = dict(name=label, segment=gate, vx_command=vx, wz_command=yaw,
                   start_s=float(start[i]), complete=bool(end - start[i] >= nominal_end - schedule[i] - 0.060),
                   fell=bool(first_fall is not None and first_fall < end))
        samples = physics_samples(model, data, frames)
        row.update(metrics(samples, vx, yaw))
        if gate == "single_recenter":
            row.update(recenter_components(samples))
            actor_yaw = ctrl[(ctrl[:, 1] / 1000 >= start[i] + 0.30) &
                             (ctrl[:, 1] / 1000 < end), 10] * yaw_divisor
            row["max_abs_actor_recenter_yaw_rad_s"] = float(np.max(np.abs(actor_yaw)))
        row["passed"] = passes(row)
        segments.append(row)
    return dict(first_fall_s=first_fall, min_height_m=float(sim[:, 5].min()),
                max_tilt_deg=float(tilt.max()), input_delays_ms=delays.tolist(),
                max_onnx_action_error=error, segments=segments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path, help="Root of the paired run directories")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--key-script", type=Path, default=HERE / "configs/dds/g1-040-continuous.keys")
    parser.add_argument("--run-prefix", default="")
    parser.add_argument("--recenter-limit", type=float, default=0.0,
                        help="Allow a bounded bench correction at the Actor input while scoring against zero turn rate")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.recenter_limit <= 0.25:
        parser.error("The recenter input limit must be in [0, 0.25] rad/s")
    schedule, sequence = read_protocol(args.key_script)
    config = HERE / "configs/native-mujoco.yaml"
    scene = yaml.safe_load(config.read_text())["robot_scene"]
    model = mujoco.MjModel.from_xml_path(str((config.parent / scene).resolve()))
    results = {}
    for policy in args.policies:
        runner, divisor = load_policy(policy)
        results[policy] = [audit(args.batch / f"{args.run_prefix}{policy}-{rep}", model, schedule, runner, divisor,
                                 sequence, args.recenter_limit)
                           for rep in range(1, args.reps + 1)]
    path = args.output or args.batch / "comparison.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
