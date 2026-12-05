"""Shared fixed-command sequences and metrics for MjLab and native MuJoCo."""

from itertools import groupby, pairwise

import numpy as np


def segment(name, seconds, x=0., yaw=0.):
    return name, round(seconds / .02), x, yaw

def protocols():
    tests = {}
    for name, x, yaw, duration in [('stand',0,0,5),('forward',.5,0,5),('backward',-.5,0,5),
                                    ('step',0,0,3),('spin_left',0,.25,3),('spin_right',0,-.25,3),
                                    ('walk_left',.5,.25,3),('walk_right',.5,-.25,3)]:
        tests[name] = [segment(name,duration,x,yaw)]
    tests['only_recenter'] = [segment('setup_turn',3,.5,.25), segment('single_recenter',3,.5)]
    tests['only_stop'] = [segment('setup_walk',3,.5), segment('single_stop',4)]
    tests['only_restart'] = [segment('setup_stand',3), segment('single_restart',3,.5)]
    for x in (.5,-.5):
        for yaw in (.25,-.25):
            key = ('forward' if x>0 else 'reverse') + ('_left' if yaw>0 else '_right')
            tests[key] = [segment('travel',3,x), segment('turn',3,x,yaw),
                          segment('recenter',3,x), segment('brake',2,x/2),
                          segment('stop',4), segment('restart',3,x)]
    return tests

def gear_protocols():
    tests = {}
    for gear, speed in (("slow", .30), ("fast", 1.0)):
        for key, sequence in protocols().items():
            tests[f"{gear}_{key}"] = [(name, n, x * speed / .5, yaw) for name, n, x, yaw in sequence]
    for direction, sign in (("forward", 1), ("reverse", -1)):
        for turn, yaw in (("straight", 0), ("left", .25), ("right", -.25)):
            tests[f"switch_{direction}_{turn}"] = [
                segment("slow", 3, sign * .30, yaw), segment("upshift", 3, sign, yaw),
                segment("downshift", 3, sign * .30, yaw), segment("recenter", 3, sign * .30),
                segment("fast_again", 3, sign), segment("stop", 3), segment("restart", 3, sign * .30),
            ]
    return tests


def first_day_protocols():
    return {
        f"first_day_{speed:.2f}": [
            segment("stand", 4), segment("walk", 4, speed), segment("stop", 4),
            segment("restart", 4, speed), segment("stop", 4),
        ]
        for speed in (.10, .20, .30)
    }


def metrics(samples, x, yaw):
    pos, heading, vel, contact, width = (samples[:,s] for s in
        [slice(0,2),2,slice(3,6),slice(6,8),8])
    delta = pos-pos[0]
    h = np.unwrap(heading)-heading[0]
    tail = vel[50:]
    support = [int(a[0])-int(a[1]) for a in contact[10:]]
    sides = [v for v,g in groupby(support) if v and len(list(g))>=2]
    return dict(mae=np.abs(tail-[x,0,yaw]).mean(0).tolist(), vx=float(tail[:,0].mean()),
                yaw_rate=float(tail[:,2].mean()), heading_deg=float(np.rad2deg(h[-1])),
                max_heading_drift_deg=float(np.rad2deg(np.abs(h).max())),
                lateral_max_m=float(np.abs(delta@[-np.sin(heading[0]),np.cos(heading[0])]).max()),
                drift_max_m=float(np.linalg.norm(delta,axis=1).max()),
                net_m=float(np.linalg.norm(delta[-1])), residual_speed=float(np.linalg.norm(tail[:,:2],axis=1).mean()),
                tail_net_m=float(np.linalg.norm(pos[-1]-pos[50])), width_m=float(width[-25:].mean()),
                switches=sum(a!=b for a,b in pairwise(sides)), airborne=float((contact[10:].sum(1)==0).mean()))
