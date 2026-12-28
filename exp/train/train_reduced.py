"""Reduced-scale reproduction of openpi `pi05_libero` (openpi scripts/train.py::main, unmodified).

Identical to pi05_libero: init pi05_base, data physical-intelligence/libero (full), transforms + norm stats (official,
shipped with the pi05_libero checkpoint), Pi0Config(pi05, action_horizon=10, discrete_state_input=False), AdamW
(clip 1.0), LR warmup 10k -> 5e-5, 30k steps, seed 42, num_workers 2, save_interval 1000.
Changed because 3090s cannot fit the official recipe (full fine-tune OOMs even with FSDP-4 at batch 4, measured):
  (1) openpi's low-mem transformation (as in pi0_libero_low_mem_finetune): gemma_2b_lora + gemma_300m_lora, LoRA
      freeze filter, EMA off;  (2) global batch 256 -> 32 (2 GPUs x 16; 32 per GPU OOMs, measured).
Bookkeeping only: keep_period 10000 (keeps 10k/20k/30k), configurable checkpoint path, wandb offline.

Usage (openpi venv, CUDA_VISIBLE_DEVICES=<2 GPUs>): train_reduced.py --exp NAME [--resume]
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "openpi/scripts"))
from common import pi05_libero_lora_config  # noqa: E402
import train as _train  # noqa: E402  (openpi/scripts/train.py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--ckpt-base", default=str(pathlib.Path(__file__).resolve().parents[2] / "pi05_home/checkpoints_local"))
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    cfg = pi05_libero_lora_config(
        batch_size=a.batch_size, exp_name=a.exp, checkpoint_base_dir=a.ckpt_base, keep_period=10_000,
        resume=a.resume, overwrite=False, wandb_enabled=True,
    )
    run_dir = pathlib.Path(__file__).resolve().parents[2] / "pi05_home/runs" / a.exp
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.txt").write_text(repr(cfg))
    (run_dir / "config.json").write_text(json.dumps({
        "base_config": "pi05_libero", "changes": {"model": "gemma_2b_lora + gemma_300m_lora (openpi low-mem)", "ema_decay": None,
        "freeze_filter": "LoRA (openpi get_freeze_filter)", "batch_size": a.batch_size}, "bookkeeping": {"keep_period": 10000,
        "checkpoint_dir": str(cfg.checkpoint_dir)}, "batch_size": cfg.batch_size, "num_train_steps": cfg.num_train_steps,
        "lr_schedule": repr(cfg.lr_schedule), "optimizer": repr(cfg.optimizer), "seed": cfg.seed, "num_workers": cfg.num_workers,
        "save_interval": cfg.save_interval, "log_interval": cfg.log_interval, "weight_loader": repr(cfg.weight_loader),
    }, indent=1))
    _train.main(cfg)
    print("TRAIN_DONE")


# Guard required: openpi's DataLoader workers use the 'spawn' start method and re-import __main__.
if __name__ == "__main__":
    main()
