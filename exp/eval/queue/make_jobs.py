"""Write the episode-level job list for the official LIBERO protocol (4 suites x 10 tasks x 50 init states).

Order = trial-major: all 40 tasks at init state 0, then all 40 at init state 1, ... so any prefix of the queue is
balanced over tasks. One job = one episode = (suite, task_id, trial_offset). Usage: make_jobs.py QUEUE_DIR [n_trials]
"""

import pathlib
import sys

q = pathlib.Path(sys.argv[1])
n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 50
suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
q.mkdir(parents=True, exist_ok=True)
(q / "claims").mkdir(exist_ok=True)
(q / "results").mkdir(exist_ok=True)
lines = [f"{s}__t{t}__k{k:02d} {s} {t} {k}" for k in range(n_trials) for s in suites for t in range(10)]
(q / "jobs.txt").write_text("\n".join(lines) + "\n")
print(len(lines), "jobs ->", q / "jobs.txt")
