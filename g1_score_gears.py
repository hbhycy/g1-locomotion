"""Summarize complete episodes by gear, preserving every segment in a transition."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def passes(row):
    if not row["complete"] or row["fell"] or max(row["mae"]) > .15:
        return False
    target = row["vx_command"]
    if abs(target) == 1 and abs(row["vx"] - target) > .10:
        return False
    name = row["segment"]
    if name in ("stand", "stop", "single_stop", "setup_stand"):
        return .20 <= row["width_m"] <= .30 and row["residual_speed"] <= .12 and row["tail_net_m"] <= .15
    if name == "step":
        return row["switches"] >= 4 and row["airborne"] <= .05 and row["net_m"] <= .15
    if name in ("spin_left", "spin_right"):
        return row["drift_max_m"] <= .25 and row["yaw_rate"] * row["wz_command"] > 0
    if name in ("recenter", "single_recenter"):
        return row["max_heading_drift_deg"] <= 10 and row["lateral_max_m"] <= .20
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    for checkpoint, rows in json.loads(args.report.read_text()).items():
        episodes = defaultdict(list)
        for row in rows:
            episodes[row["protocol"], row["rep"]].append(row)
        print("checkpoint", checkpoint)
        scores = defaultdict(list)
        for (name, _), samples in episodes.items():
            scores[name].append(all(passes(row) for row in samples))
        for name, values in scores.items():
            print(f"{name:30s} {sum(values)}/{len(values)}")


if __name__ == "__main__":
    main()
