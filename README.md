# π0.5 on LIBERO with two RTX 3090 GPUs

A reduced-budget fine-tuning run reached **93.20%** success on LIBERO. We measured **96.75%** with the released π0.5-LIBERO checkpoint on the same 2,000 initial states. The largest gap was on LIBERO-10, the long-horizon suite.

## Check the results

Run `python3 analyze.py` from this directory. It uses the Python standard library, checks the coverage of all 6,800 episode outcomes and prints task-level comparisons. No weights or GPU are needed.

| Suite | Official checkpoint evaluated here | Reduced run | Change in percentage points |
|---|---:|---:|---:|
| Spatial | 492/500 | 480/500 | −2.40 |
| Object | 489/500 | 492/500 | +0.60 |
| Goal | 489/500 | 465/500 | −4.80 |
| LIBERO-10 | 465/500 | 427/500 | −7.60 |
| **All** | **1,935/2,000** | **1,864/2,000** | **−3.55** |

Each suite has 10 tasks with 50 initial states each. Both policies used the EGL renderer and client seed 7. The official checkpoint alone succeeded in 123 pairs and the reduced run alone succeeded in 52. Two tasks account for 28 of the net 71 successes separating the runs. Moving a mug into the microwave and closing it (LIBERO-10 task 9) went from 49 to 32 successes. Placing a wine bottle on a rack (Goal task 9) went from 48 to 37.

## Training and interpretation

We used the [openpi training configuration](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py) for π0.5-LIBERO as a starting point. The reduced run used LoRA on both the vision-language backbone and action expert, disabled EMA and changed global batch size from 256 to 32. We initialized from π0.5-base and used the normalization statistics distributed with π0.5-LIBERO.

- Hardware and time for training were two RTX 3090 GPUs (24 GiB each) and approximately 43 hours 34 minutes.
- Training seed 42, 30,000 optimizer steps, 16 samples per device. The run processed 960,000 sample presentations, one eighth of the reference configuration at the same step count. This ratio describes sample presentations only. It does not measure FLOPs, wall time or GPU cost.
- On the same first 10 initial states per task (400 episodes), success rose from 76.00% at checkpoint 10000 to 90.75% at 20000 and 93.25% at 29999. The final checkpoint is zero-indexed.
- The [upstream benchmark](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md) reports 96.85%. The table uses our own paired evaluation of the released checkpoint.

This is one training seed and one simulated benchmark. Several training settings changed together, so this comparison cannot identify the effect of LoRA alone. Episodes are grouped by task, and matching initial states does not guarantee identical policy randomness. The episode-level McNemar test is exploratory. It does not quantify variability across training seeds or generalization to new tasks or physical robots.

## Contents

- [Episode outcomes](results/episodes.csv) use the key `policy, suite, task, init` and binary `success`. Task and initial-state IDs are zero-based. The two full EGL runs and two smaller intermediate runs account for 4,800 rows. Another 2,000 rows record an auxiliary evaluation of the official checkpoint with OSMesa. It is excluded from the primary comparison.
- [Training curve](results/training.csv) contains 300 observations from steps 0 through 29900 at intervals of 100. [Training settings](results/train_config.json) omit the original server path.
- [Run instructions](REPRODUCE.md) and [scripts](exp/) document the training configuration, serving wrappers and episode-level evaluation. Paths and client defaults were adapted for portability. The archived outcomes were checked against the original run files. Training was not repeated during packaging.

Trained weights, upstream code, datasets, virtual environments, machine-specific logs and videos are excluded. The original fine-tuned checkpoint was unavailable when this archive was assembled. The archived evaluation can be reanalyzed directly. Running the reduced policy again requires new training or a separately retained checkpoint.
