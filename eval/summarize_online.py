"""Summarize online episodes: results/online/<set>/<condition>/<persona>/<task>/episode.json

  uv run python -m eval.summarize_online results/online/oracle
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    root = Path(sys.argv[1])  # long tasks add sub-goal columns (Experiment 3)
    by = defaultdict(list)
    for f in sorted(root.glob("*/*/*/episode.json")):
        ep = json.loads(f.read_text())
        by[f.parts[-4]].append(ep)
    long = any("subgoal_success" in e["check"] for eps in by.values() for e in eps)
    extra = f" {'subgoals':>8s} {'sub+prefs':>9s}" if long else ""
    print(f"{'cond':5s} {'n':>3s} {'success':>8s} {'all prefs':>9s} {'adherence':>9s} {'collateral':>10s} {'steps':>6s} {'looped':>6s}" + extra)
    for cond, eps in sorted(by.items()):
        n = len(eps)
        succ = sum(e["check"]["success"] for e in eps)
        joint = sum(e["check"]["joint"] for e in eps)
        adh = sum(e["check"]["adherence"] for e in eps) / n
        coll = sum(bool(e["check"]["collateral"]) for e in eps)
        steps = sum(e["steps"] for e in eps) / n
        loop = sum(bool(e.get("looped")) for e in eps)
        row = f"{cond:5s} {n:3d} {succ:>4d}/{n:<3d} {joint:>5d}/{n:<3d} {adh:>9.0%} {coll:>6d}/{n:<3d} {steps:>6.1f} {loop:>6d}"
        if long:  # long tasks: fraction of sub-goals done, and done with all their preferences
            sg = sum(e["check"].get("subgoal_success", float(e["check"]["success"])) for e in eps) / n
            sj = sum(e["check"].get("subgoal_joint", float(e["check"]["joint"])) for e in eps) / n
            row += f" {sg:>8.0%} {sj:>9.0%}"
        print(row)
    print()
    for cond, eps in sorted(by.items()):
        for e in eps:
            bad = [k for k, v in e["check"]["prefs"].items() if not v]
            print(f"  {cond} {e['persona']} {e['task_id']:12s} success={e['check']['success']} "
                  f"missed_prefs={bad} steps={e['steps']}{' LOOP' if e.get('looped') else ''}")


if __name__ == "__main__":
    main()
