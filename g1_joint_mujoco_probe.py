"""Drive the native deployment scene with a single joint ONNX policy and fixed commands."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator
import yaml

from g1_joint_protocols import gear_protocols, metrics, protocols

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "configs/native-mujoco.yaml"
OUTPUT = ROOT / "runs/native-mujoco"


def rollout(model, data, infer, metadata, sequence, initial_pose, viewer=None):
    names = metadata["joint_names"].split(",")
    joint = np.array([model.joint(name).id for name in names])
    actuators = model.actuator_trnid[:, 0]
    motor = [actuators.tolist().index(j) for j in joint]
    q, dq = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
    numeric = lambda name: np.fromstring(metadata[name], sep=",")
    offset, scale = numeric("default_joint_pos"), numeric("action_scale")
    kp, kd = numeric("joint_stiffness"), numeric("joint_damping")
    feet = [model.body(side + "_ankle_roll_link").id for side in ("left", "right")]
    ground = model.body("world").id
    divisor = float(metadata["yaw_command_input_divisor"])
    substeps = round(.02 / model.opt.timestep)
    assert np.isclose(substeps * model.opt.timestep, .02)
    data.qpos[:] = initial_pose
    mujoco.mj_forward(model, data)
    previous = np.zeros(len(names))
    phase_tick = 0
    rows = []
    start = time.monotonic()
    for name, ticks, vx, wz in sequence:
        moving = bool(vx or wz or name == "step")
        if viewer is not None:
            print(f"{name}  vx={vx:+.2f} m/s  yaw={wz:+.2f} rad/s", flush=True)
        samples = []
        fell = False
        for _ in range(ticks):
            rot = data.body("pelvis").xmat.reshape(3, 3)
            angle = phase_tick * .02 * 2 * np.pi / .6
            phase = [np.sin(angle), np.cos(angle)] if moving else [0., 0.]
            gyro = data.sensor("imu_gyro").data
            obs = np.r_[gyro, -rot[2], vx, 0., wz / divisor, phase,
                        data.qpos[q] - offset, data.qvel[dq], previous]
            action = infer.run(["actions"], {"obs": obs[None].astype(np.float32)})[0][0]
            target = offset + action * scale
            previous = action
            phase_tick = phase_tick + 1 if moving else 0
            heading = np.arctan2(rot[1, 0], rot[0, 0])
            width = (data.xpos[feet[0]] - data.xpos[feet[1]]) @ [-np.sin(heading), np.cos(heading), 0]
            contacts = model.geom_bodyid[data.contact.geom[:data.ncon]]
            support = [np.any(np.any(contacts == foot, axis=1) & np.any(contacts == ground, axis=1)) for foot in feet]
            samples.append(np.r_[data.qpos[:2], heading, (rot.T @ data.qvel[:3])[:2], gyro[2], support, width])
            for _ in range(substeps):
                data.ctrl[motor] = kp * (target - data.qpos[q]) - kd * data.qvel[dq]
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            if viewer is not None:
                if not viewer.is_running():
                    return rows
                with viewer.lock():
                    viewer.cam.lookat[:] = data.body("pelvis").xpos
                viewer.sync()
                time.sleep(max(0., start + data.time - time.monotonic()))
            if data.body("pelvis").xmat[8] < np.cos(np.deg2rad(70)):
                fell = True
                break
        row = dict(segment=name, vx_command=vx, wz_command=wz, fell=fell, observed_steps=len(samples))
        if len(samples) > 50:
            row.update(metrics(np.array(samples), vx, wz))
        rows.append(row)
        if fell:
            break
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speed", type=float, choices=(.3, .4, .5, 1.0), default=.3)
    parser.add_argument("--gear-tests", action="store_true", help="Exercise both gears and switches")
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--view", help="Watch a named fixed sequence live")
    args = parser.parse_args()
    policy = args.policy
    tests = gear_protocols() if args.gear_tests else protocols()
    if args.view and args.view not in tests:
        parser.error(f"Unknown sequence; choose from {', '.join(tests)}")
    document = onnx.load(policy)
    metadata = {p.key: p.value for p in document.metadata_props}
    assert metadata["observation_names"] == "base_ang_vel,projected_gravity,command,phase,joint_pos,joint_vel,actions"
    infer = ReferenceEvaluator(document)
    config = yaml.safe_load(CONFIG.read_text())
    scene = (CONFIG.parent / config["robot_scene"]).resolve()
    if not scene.is_file():
        parser.error("Run bash setup_upstream.sh to obtain the pinned G1 scene")
    model = mujoco.MjModel.from_xml_path(str(scene))
    results = {}
    for key, sequence in tests.items():
        if args.view and key != args.view:
            continue
        adjusted = [(name, n, x * (args.speed / .5), yaw) for name, n, x, yaw in sequence]
        if args.gear_tests:
            adjusted = sequence
        data = mujoco.MjData(model)
        with ExitStack() as stack:
            viewer = None
            if args.view:
                from mujoco.viewer import launch_passive
                viewer = stack.enter_context(launch_passive(model, data))
                with viewer.lock():
                    viewer.cam.distance = 2.5
            results[key] = rollout(model, data, infer, metadata, adjusted, config["initial_qpos"], viewer)
    if args.view:
        return
    report = dict(speed=None if args.gear_tests else args.speed, gear_tests=args.gear_tests, onnx_sha256=sha256(policy.read_bytes()).hexdigest(),
                  scene=str(scene.relative_to(ROOT)), physics_dt=model.opt.timestep, control_dt=.02,
                  initialization="configs/native-mujoco.yaml initial_qpos, zero velocity, direct policy at t=0",
                  protocols=results)
    output_dir = args.output_dir or OUTPUT
    output_dir.mkdir(parents=True, exist_ok=True)
    outfile = output_dir / ("native-mujoco-gears.json" if args.gear_tests else
                            f"native-mujoco-v{round(100 * args.speed):03}.json")
    outfile.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(outfile)


if __name__ == "__main__":
    main()
