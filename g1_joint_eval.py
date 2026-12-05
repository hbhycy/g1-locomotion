"""Evaluate joint locomotion checkpoints on paired scripted command segments."""
import argparse
import csv
from dataclasses import fields
import json
from pathlib import Path
import numpy as np
import torch
from g1_closed_loop_eval import (fixed_command_config, TASK, DEVICE, load_rl_cfg, load_policy,
                                 ManagerBasedRlEnv, RslRlVecEnvWrapper, command_slice)
from g1_commands import JointVelocityCommandCfg
from g1_joint_protocols import first_day_protocols, gear_protocols, metrics, protocols, segment
from g1_rewards import mode_phase, scaled_commands

def write_fast_yaw_trace(path, tests, lanes, data, end):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("protocol", "rep", "segment", "segment_step", "vx_command",
                         "wz_command", "vx", "wz", "heading_rad", "left_contact", "right_contact"))
        for lane, (protocol, rep) in enumerate(lanes):
            if protocol != "fast_only_recenter" and not protocol.startswith("switch_forward_"):
                continue
            tick = 0
            for name, count, vx_command, wz_command in tests[protocol]:
                for local_tick in range(count):
                    sample = data[tick, lane]
                    writer.writerow((protocol, rep, name, local_tick, vx_command, wz_command,
                                     sample[3], sample[5], sample[2], int(sample[6]), int(sample[7])))
                    tick += 1
                    if end[tick - 1, lane]:
                        break
                if end[tick - 1, lane]:
                    break


def write_step_trace(path, lanes, selected, foot_samples, data, end):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("protocol", "rep", "tick", "left_contact", "right_contact",
                         "left_site_z_m", "right_site_z_m", "left_load_n", "right_load_n"))
        for col, lane in enumerate(selected):
            protocol, rep = lanes[lane]
            for tick, values in enumerate(foot_samples[:, col]):
                writer.writerow((protocol, rep, tick, *data[tick, lane, 6:8].astype(int), *values))
                if end[tick, lane]:
                    break


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, help="A baseline for non-turning controls")
    parser.add_argument("--diagnostic-run", type=Path)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--indices", type=int, nargs="+", help="Evaluate selected diagnostic checkpoints")
    parser.add_argument("--output", type=Path, help="Explicit JSON destination")
    parser.add_argument("--speed-sweep", action="store_true")
    parser.add_argument("--gear-tests", action="store_true")
    parser.add_argument("--first-day", action="store_true",
                        help="Exercise stand, start, stop and restart with the first-day forward speed range")
    parser.add_argument("--step-trace", type=Path, help="Record foot contact, site height and vertical load for the first 3 s of stepping and standing")
    parser.add_argument("--fast-yaw-trace", type=Path, help="New CSV for fast recenter and forward gear switches")
    parser.add_argument("--delay-stress", action="store_true", help="Use a fixed one-policy-step sensor lag and four-physics-step position target lag")
    parser.add_argument("--sensor-delay-steps", type=int, choices=(0, 1),
                        help="Fixed sensor lag in 20 ms policy steps")
    parser.add_argument("--actuator-delay-steps", type=int, choices=range(5),
                        help="Fixed position-target lag in 5 ms physics steps")
    args=parser.parse_args()
    explicit_delay = args.sensor_delay_steps is not None or args.actuator_delay_steps is not None
    traces = [path.resolve() for path in (args.step_trace, args.fast_yaw_trace) if path]
    if traces and (not args.gear_tests or not args.indices or len(args.indices) != 1):
        parser.error("traces require --gear-tests and one checkpoint index")
    if len(traces) != len(set(traces)) or any(p.exists() or (args.output and p == args.output.resolve()) for p in traces):
        parser.error("choose separate new files for traces and JSON output")
    if args.delay_stress and explicit_delay:
        parser.error("choose --delay-stress or specify individual delays")
    if (args.delay_stress or explicit_delay) and not (args.gear_tests or args.first_day):
        parser.error("delay tests require --gear-tests or --first-day")
    sensor_steps = 1 if args.delay_stress else (args.sensor_delay_steps or 0)
    actuator_steps = 4 if args.delay_stress else (args.actuator_delay_steps or 0)
    if args.gear_tests and args.first_day:
        parser.error("choose --gear-tests or --first-day")
    if (args.gear_tests or args.first_day) and (
        not args.diagnostic_run or not args.output or args.control or args.speed_sweep
    ):
        parser.error("gear and first-day tests require --diagnostic-run and --output, without --control or --speed-sweep")
    if args.speed_sweep and (not args.output or args.control):
        parser.error("speed sweep requires its own output and the joint policy")
    if args.indices and not args.diagnostic_run:
        parser.error("--indices requires --diagnostic-run")
    if (args.seed != 71 or args.indices) and not args.output:
        parser.error("Use --output for a separate evaluation result")
    tests=gear_protocols() if args.gear_tests else protocols()
    if args.first_day:
        tests = first_day_protocols()
    if args.speed_sweep:
        tests={f"vx{x:+.2f}":[segment("speed",5,x)] for x in
               (-.70,-.60,-.50,-.40,-.30,.30,.40,.50,.60,.70)}
    if args.control:
        tests={k:tests[k] for k in ("stand","forward","backward","only_stop","only_restart")}
    lanes=[(key,rep) for key in tests for rep in range(5)]
    cfg=fixed_command_config((0,0,0))
    cmd=cfg.commands['twist']
    cfg.commands['twist']=JointVelocityCommandCfg(**{f.name:getattr(cmd,f.name) for f in fields(cmd)},turns=True)
    for group in ('actor','critic'):
        cfg.observations[group].terms['phase'].func=mode_phase
        if args.diagnostic_run:
            cfg.observations[group].terms['command'].func=scaled_commands
            cfg.observations[group].terms['command'].params["yaw_scale"]=25.0
    cfg.scene.num_envs=len(lanes)
    if args.gear_tests or args.first_day:
        cfg.episode_length_s = 24.0
    if sensor_steps:
        for name in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            sensor = cfg.observations["actor"].terms[name]
            sensor.delay_min_lag = sensor.delay_max_lag = sensor_steps
    if actuator_steps:
        from mjlab.actuator import DelayedActuatorCfg
        articulation = cfg.scene.entities["robot"].articulation
        articulation.actuators = tuple(DelayedActuatorCfg(base_cfg=a, delay_min_lag=actuator_steps, delay_max_lag=actuator_steps)
                                       for a in articulation.actuators)
    if args.gear_tests or args.first_day:
        suite = "First-day" if args.first_day else "Gear"
        print(f"{suite} evaluation: seed={args.seed} sensor_steps={sensor_steps} actuator_steps={actuator_steps}",
              flush=True)
    cfg.seed=args.seed
    raw=ManagerBasedRlEnv(cfg,device=DEVICE)
    rl=load_rl_cfg(TASK)
    env=RslRlVecEnvWrapper(raw,clip_actions=rl.clip_actions)
    robot=raw.scene['robot']
    ankles=[robot.find_bodies(side+'_ankle_roll_link')[0][0] for side in ('left','right')]
    if args.step_trace:
        step_lanes = [i for i, (key, _) in enumerate(lanes) if key.endswith(("_step", "_stand"))]
        step_ids = torch.tensor(step_lanes, device=DEVICE)
        foot_sites = [robot.find_sites(side + "_foot")[0][0] for side in ("left", "right")]
        step_length = tests["slow_step"][0][1]
    term=raw.command_manager.get_term('twist')
    run=args.diagnostic_run or next(Path('cloud/results/g1-040joint').glob('unit*/logs/rsl_rl/*/*'))
    out={}
    indices=[29588,26100,26600,27100,27600,28100,28600,29100]
    paths=[args.control] if args.control else [run/f'model_{i}.pt' for i in indices]
    output='G1-040joint-control.json' if args.control else 'G1-040joint-eval.json'
    if args.diagnostic_run:
        paths=([run/f"model_{i}.pt" for i in args.indices] if args.indices else sorted(run.glob("model_*.pt")))
        if not paths:
            raise FileNotFoundError(run)
        output=run.resolve()/"diagnostic-eval.json"
    for checkpoint in paths:
        index=int(checkpoint.stem.split('_')[-1])
        policy=load_policy(checkpoint,env,rl)
        raw.common_step_counter=0
        raw.reset(seed=args.seed)
        term.time_left.fill_(100)
        schedule={}
        for i,(key,rep) in enumerate(lanes):
            start=0
            for name,n,x,y in tests[key]:
                schedule.setdefault(start,[]).append((i,name,n,x,y))
                start+=n
        foot_frames=[]
        states=[]
        dones=[]
        falls=[]
        for tick in range(max(sum(s[1] for s in seq) for seq in tests.values())):
            if tick in schedule:
                for i,name,n,x,y in schedule[tick]:
                    moving=bool(x or y or name=='step')
                    if tick==0 or term.is_standing_env[i]:
                        term.phase_start[i]=raw.common_step_counter
                    term.is_standing_env[i]=not moving
                    term.in_place[i]=moving and x==0
                    term.command[i,0]=x
                    term.command[i,2]=y
                obs=env.get_observations().clone(recurse=False)
                if sensor_steps:
                    # Change only the scripted inputs so the sensors advance once per policy step.
                    actor = obs['actor'].clone()
                    cmd_slice = command_slice(raw)
                    assert raw.observation_manager.active_terms['actor'][2:4] == ['command', 'phase']
                    actor[:,cmd_slice] = scaled_commands(raw, 'twist', 25.)
                    actor[:,cmd_slice.stop:cmd_slice.stop+2] = mode_phase(raw, **cfg.observations['actor'].terms['phase'].params)
                    obs['actor'] = actor
                else:
                    obs['actor']=raw.observation_manager.compute_group('actor',update_history=True)
                expected=term.command.clone()
                if args.diagnostic_run:
                    expected[:,2]/=25.0
                assert torch.allclose(obs['actor'][:,command_slice(raw)],expected)
            d=robot.data
            if args.step_trace and tick < step_length:
                heights = d.site_pos_w[:, foot_sites, 2].index_select(0, step_ids)
                loads = raw.scene["feet_ground_contact"].data.force[..., 2].index_select(0, step_ids).abs()
                foot_frames.append(torch.cat((heights, loads), dim=1))
            delta=d.body_link_pos_w[:,ankles[0]]-d.body_link_pos_w[:,ankles[1]]
            width=delta[:,1]*d.heading_w.cos()-delta[:,0]*d.heading_w.sin()
            states.append(torch.cat([d.root_link_pos_w[:,:2],d.heading_w[:,None],d.root_link_lin_vel_b[:,:2],
                          d.root_link_ang_vel_b[:,2:3],raw.scene['feet_ground_contact'].data.current_contact_time>0,width[:,None]],1))
            obs,_,done,_=env.step(policy(obs))
            dones.append(done.clone())
            falls.append(raw.termination_manager.get_term('fell_over').clone())
        data=torch.stack(states).cpu().numpy()
        end=torch.stack(dones).cpu().numpy()
        fell=torch.stack(falls).cpu().numpy()
        if args.step_trace:
            write_step_trace(args.step_trace, lanes, step_lanes, torch.stack(foot_frames).cpu().numpy(), data, end)
        if args.fast_yaw_trace:
            write_fast_yaw_trace(args.fast_yaw_trace, tests, lanes, data, end)
        rows=[]
        for start,entries in schedule.items():
            for i,name,n,x,y in entries:
                previous_end=bool(end[:start,i].any())
                hits=np.flatnonzero(end[start:start+n,i])
                observed=0 if previous_end else int(hits[0]+1 if len(hits) else n)
                complete=not previous_end and not len(hits)
                rows.append(dict(protocol=lanes[i][0],rep=lanes[i][1],segment=name,vx_command=x,wz_command=y,complete=complete,
                                 fell=bool(fell[:start+n,i].any()), observed_s=observed*.02,
                                 **(metrics(data[start:start+observed,i],x,y) if observed>50 else {})))
        out[index]=rows
        (args.output or (Path('evidence')/output)).write_text(json.dumps(out,indent=1))
        print('SCORED',index,flush=True)
    raw.close()

if __name__=='__main__':
    main()
