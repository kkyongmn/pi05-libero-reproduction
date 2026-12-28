# Run notes

Use the repository root as the working directory. For analysis of the archived outcomes just run `python3 analyze.py`. The rest describes a new training run and requires substantial disk space and GPU time.

## Upstream dependencies

Use the openpi Python 3.11 environment for training and serving and a separate Python 3.8 environment for the [LIBERO client](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md). Follow the upstream installation instructions at the pinned revision. The original setup used JAX 0.5.3 and PyTorch 2.7.1+cu126 for training.

```bash
export GIT_LFS_SKIP_SMUDGE=1
git clone https://github.com/Physical-Intelligence/openpi.git openpi
git -C openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
git -C openpi submodule update --init --recursive
(cd openpi && uv sync --frozen --python 3.11 && uv pip install -e .)
source openpi/.venv/bin/activate
export PI05_HOME="$PWD/pi05_home"
export OPENPI_DATA_HOME="$PI05_HOME/checkpoints"
export HF_LEROBOT_HOME="$PI05_HOME/data/lerobot"
export WANDB_MODE=offline
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
```

## Data and training

The dataset is [physical-intelligence/libero](https://huggingface.co/datasets/physical-intelligence/libero) at the revision below. Use the original providers for access to data and weights. The released LIBERO assets provide normalization statistics. The reduced model initializes from the base parameters.

```bash
python - <<'PY'
import os
from huggingface_hub import snapshot_download
from openpi.shared import download
for checkpoint in ("pi05_base", "pi05_libero"):
    download.maybe_download("gs://openpi-assets/checkpoints/" + checkpoint)
snapshot_download("physical-intelligence/libero", repo_type="dataset",
                  revision="a4336d589d589045d1c56423ffdf3b88a0e19b1f",
                  local_dir=os.path.join(os.environ["HF_LEROBOT_HOME"], "physical-intelligence/libero"))
PY
CUDA_VISIBLE_DEVICES=0,1 python exp/train/train_reduced.py --exp reduced --batch-size 32
```

Adjust GPU IDs to your allocation. The local checkpoint path defaults to `pi05_home/checkpoints_local/pi05_libero/reduced/<step>`. To resume, add `--resume` to the same training command.

## Evaluation

From the training environment, run one policy at a time on a trusted isolated machine. The upstream server listens on all interfaces. Set the memory fraction lower for evaluation if sharing the GPU with simulation.

```bash
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.5
python exp/eval/serve_policy_nokeepalive.py --env LIBERO --port 8000
# Alternatively, after training
python exp/eval/serve_custom.py --port 8000 policy:checkpoint \
  --policy.config pi05_libero_lora --policy.dir "$PI05_HOME/checkpoints_local/pi05_libero/reduced/29999"
```

In a second terminal with the LIBERO environment active, set up EGL and the LIBERO assets as in the upstream instructions. Use a fresh output directory per policy. The original runs used separate episode jobs with multiple client workers. This sequential example visits the same initial states. Inference order may affect stochastic outputs.

```bash
set -e
export MUJOCO_GL=egl
export PYTHONPATH="$PWD/openpi/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
Q=pi05_home/eval/new_run
test ! -e "$Q"
python exp/eval/queue/make_jobs.py "$Q" 50
while read -r id suite task k; do
  python exp/eval/libero_eval_subset.py --suite "$suite" --task-ids "$task" \
    --trials 1 --trial-offset "$k" --seed 7 --out "$Q/results/$id"
done < "$Q/jobs.txt"
python exp/eval/queue/aggregate.py "$Q"
```

For intermediate steps use 10 initial states per task. Check for missing episodes or infrastructure errors before interpreting results. With both full queues complete use `python exp/eval/queue/compare_runs.py QUEUE_OFFICIAL QUEUE_REDUCED`. The primary comparison uses the same EGL settings for both.
