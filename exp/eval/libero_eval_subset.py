"""Run the official openpi LIBERO client (examples/libero/main.py, unmodified) on a subset of tasks.

The only change is which task ids are visited: the suite object is wrapped so `n_tasks` / `get_task*` expose
the chosen ids. Episodes use the same init states (episode_idx 0..N-1), seed, replan_steps, resize and max_steps as
the official client, so initial states match. Policy randomness may differ between runs.
--trial-offset k shifts to init states k.. so a full run can be split into chunks.
Per-episode success is parsed from the official log lines into <out>/metrics.json.

Usage (libero venv): python libero_eval_subset.py --suite libero_spatial --task-ids 0 --trials 2 --out DIR [--port 8000]
"""

import argparse
import json
import logging
import pathlib
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="libero_spatial")
ap.add_argument("--task-ids", default="0", help="comma separated, or 'all'")
ap.add_argument("--trials", type=int, default=50)
ap.add_argument("--trial-offset", type=int, default=0, help="use init states [offset, offset+trials) — same episodes as a full run")
ap.add_argument("--out", required=True)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

openpi_dir = pathlib.Path(__file__).resolve().parents[2] / "openpi"
sys.path.insert(0, str(openpi_dir / "examples" / "libero"))
import main as official  # noqa: E402  (openpi/examples/libero/main.py)
import functools  # noqa: E402

import websockets.sync.client as _wsc  # noqa: E402

# Transport only: the policy server answers handshakes only between (blocking) inferences, which take 12-20 s on CPU,
# so the default 10 s open_timeout fails when the server is busy with another client. The libero venv's websockets
# sync client has no keepalive ping; the server-side ping is disabled in serve_policy_nokeepalive.py.
_wsc.connect = functools.partial(_wsc.connect, open_timeout=300)

out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)


class _Subset:
    def __init__(self, suite, ids):
        self._s, self._ids = suite, ids
        self.n_tasks = len(ids)

    def get_task(self, i):
        return self._s.get_task(self._ids[i])

    def get_task_init_states(self, i):
        return self._s.get_task_init_states(self._ids[i])[a.trial_offset :]

    def __getattr__(self, k):
        return getattr(self._s, k)


_orig = official.benchmark.get_benchmark_dict


def _patched():
    d = dict(_orig())
    full = d[a.suite]()
    ids = list(range(full.n_tasks)) if a.task_ids == "all" else [int(x) for x in a.task_ids.split(",")]
    d[a.suite] = lambda: _Subset(full, ids)
    return d


official.benchmark.get_benchmark_dict = _patched

log_file = out / "eval.log"
logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(log_file), logging.StreamHandler()], force=True)
args = official.Args(
    host=a.host, port=a.port, task_suite_name=a.suite, num_trials_per_task=a.trials,
    video_out_path=str(out / "videos"), seed=a.seed,
)
official.eval_libero(args)

# Parse official log lines: "Task: <desc>", "Success: True/False".
episodes, task, infra_errors = [], None, []
for line in log_file.read_text().splitlines():
    if m := re.search(r"Task: (.*)$", line):
        task = m.group(1)
    elif "Caught exception" in line:
        infra_errors.append(line)
    elif m := re.search(r"Success: (True|False)", line):
        episodes.append({"task": task, "success": m.group(1) == "True", "infra_error": bool(infra_errors)})
n = len(episodes)
metrics = {
    "suite": a.suite, "task_ids": a.task_ids, "trials_per_task": a.trials, "trial_offset": a.trial_offset, "seed": a.seed,
    "episodes": n, "successes": sum(e["success"] for e in episodes),
    "success_rate": (sum(e["success"] for e in episodes) / n) if n else None, "per_episode": episodes,
    "infra_errors": infra_errors,
}
(out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
print(json.dumps({k: v for k, v in metrics.items() if k != "per_episode"}))
