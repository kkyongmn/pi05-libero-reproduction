"""Audit archived outcomes and compare the same initial states. Python 3, standard library."""
import csv
import math
from collections import defaultdict
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
N = {"official": 50, "lora_10000": 10, "lora_20000": 10, "lora_29999": 50, "official_osmesa": 50}


def load():
    runs = defaultdict(dict)
    with (Path(__file__).parent / "results/episodes.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            run = runs[row["policy"]]
            key = row["suite"], int(row["task"]), int(row["init"])
            if key in run or row["success"] not in ("0", "1"):
                raise ValueError(row)
            run[key] = int(row["success"])
    if runs.keys() != N.keys():
        raise ValueError("Unexpected set of policies")
    for name, n in N.items():
        expected = {(s, t, i) for s in SUITES for t in range(10) for i in range(n)}
        if runs[name].keys() != expected:
            raise ValueError(f"Missing or unexpected episode IDs in {name}")
    return runs


def main():
    runs = load()
    print("Policy                All evaluated        First 10 states per task")
    for name, run in runs.items():
        early = sum(v for (_, _, i), v in run.items() if i < 10)
        k = sum(run.values())
        print(f"{name:20} {k:4}/{len(run):4} {k/len(run):7.2%}     {early}/400 {early/400:7.2%}")

    a, b = runs["official"], runs["lora_29999"]
    print("\nSuite             Official   LoRA   Gap (pp)   Official only   LoRA only")
    for suite in (*SUITES, "all"):
        ids = [key for key in a if suite in ("all", key[0])]
        x = sum(a[key] for key in ids)
        y = sum(b[key] for key in ids)
        u = sum(a[key] > b[key] for key in ids)
        v = sum(a[key] < b[key] for key in ids)
        n = len(ids)
        print(f"{suite:16} {x/n:8.2%} {y/n:8.2%} {(y-x)*100/n:8.2f} {u:12} {v:13}")
    discordant = u + v
    p = 2 * sum(math.comb(discordant, i) for i in range(min(u, v) + 1)) / 2**discordant
    print(f"Overall exact McNemar p (episode-level, exploratory) = {min(p, 1):.3g}")
    tasks = []
    for suite in SUITES:
        for task in range(10):
            keys = [(suite, task, i) for i in range(50)]
            x, y = (sum(run[k] for k in keys) for run in (a, b))
            tasks.append((y-x, suite, task, x, y))
    print("\nTask differences sorted by LoRA minus official successes (50 trials each)")
    for gap, suite, task, x, y in sorted(tasks):
        print(f"{suite:16} t{task}  {x:2} -> {y:2}  {gap:+3}")


if __name__ == "__main__":
    main()
