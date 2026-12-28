"""Paired comparison of two LIBERO queues that ran the same episode ids (same suite/task/init state).
Reports per-suite rates on the common episodes, discordant counts, and an exact two-sided McNemar (binomial) p-value.
Usage: compare_runs.py QUEUE_A QUEUE_B"""

import json
import math
import pathlib
import sys


def load(q):
    out = {}
    for d in (pathlib.Path(q) / "results").iterdir():
        m = d / "metrics.json"
        if not m.exists():
            continue
        r = json.loads(m.read_text())
        if r["episodes"] == 1 and not r.get("infra_errors"):
            out[d.name] = r["successes"] == 1
    return out


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


A, B = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(A) & set(B))
print(f"A={sys.argv[1]}  B={sys.argv[2]}  common episodes={len(common)}")
rows = {}
for suite in ["libero_spatial", "libero_object", "libero_goal", "libero_10", "all"]:
    ids = [i for i in common if suite == "all" or i.startswith(suite + "__")]
    n = len(ids)
    a = sum(A[i] for i in ids)
    b_ = sum(B[i] for i in ids)
    only_a = sum(A[i] and not B[i] for i in ids)
    only_b = sum(B[i] and not A[i] for i in ids)
    p = mcnemar_exact(only_a, only_b)
    rows[suite] = dict(n=n, A=a, B=b_, A_only=only_a, B_only=only_b, p=p)
    if n:
        print(f"{suite:15s} n={n:4d}  A {100 * a / n:5.1f}%  B {100 * b_ / n:5.1f}%  A-only {only_a:3d}  B-only {only_b:3d}  McNemar p={p:.3f}")
print(json.dumps(rows))
