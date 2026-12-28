"""Aggregate episode results of a LIBERO queue: per-suite / per-task success with Wilson 95% CI vs openpi's reported numbers.
Usage: aggregate.py QUEUE_DIR [--out summary.json]"""

import collections
import json
import math
import pathlib
import sys

REPORTED = {"libero_spatial": 98.8, "libero_object": 98.2, "libero_goal": 98.0, "libero_10": 92.4}  # openpi README, pi05 @30k


def wilson(s, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


q = pathlib.Path(sys.argv[1])
per_suite, per_task, failed = collections.defaultdict(list), collections.defaultdict(list), []
for d in sorted((q / "results").iterdir()):
    m = d / "metrics.json"
    suite, t, k = d.name.split("__")
    if not m.exists() or json.loads(m.read_text())["episodes"] != 1 or json.loads(m.read_text()).get("infra_errors"):
        failed.append(d.name)
        continue
    ok = json.loads(m.read_text())["successes"] == 1
    per_suite[suite].append(ok)
    per_task[(suite, int(t[1:]))].append(ok)

rows, tot_s, tot_n = [], 0, 0
print(f"{'suite':16s} {'n':>4s} {'succ%':>6s}  {'95% CI (Wilson)':>16s}  reported")
for s in REPORTED:
    v = per_suite.get(s, [])
    n, k = len(v), sum(v)
    tot_s, tot_n = tot_s + k, tot_n + n
    lo, hi = wilson(k, n)
    rows.append({"suite": s, "n": n, "successes": k, "rate": 100 * k / n if n else None, "ci95": [lo, hi], "reported": REPORTED[s]})
    print(f"{s:16s} {n:4d} {100 * k / n if n else float('nan'):6.1f}  [{lo:5.1f}, {hi:5.1f}]  {REPORTED[s]}")
lo, hi = wilson(tot_s, tot_n)
print(f"{'all':16s} {tot_n:4d} {100 * tot_s / tot_n if tot_n else float('nan'):6.1f}  [{lo:5.1f}, {hi:5.1f}]  96.85")
print("failed/incomplete/infra-error jobs (excluded):", failed)
summary = {
    "per_suite": rows, "all": {"n": tot_n, "successes": tot_s, "ci95": [lo, hi], "reported_avg": 96.85},
    "per_task": {f"{s}/t{t}": [sum(v), len(v)] for (s, t), v in sorted(per_task.items())}, "failed": failed,
}
out = q / "summary.json" if "--out" not in sys.argv else pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
out.write_text(json.dumps(summary, indent=2))
