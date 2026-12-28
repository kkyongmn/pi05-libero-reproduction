"""Shared helpers: openpi TrainConfigs derived from official ones without editing openpi source."""

import dataclasses
import os
import pathlib

from openpi.training import config as _config

PI05_HOME = pathlib.Path(os.environ.get("PI05_HOME", pathlib.Path(__file__).resolve().parents[1] / "pi05_home"))
CKPT = PI05_HOME / "checkpoints/openpi-assets/checkpoints"
# Norm stats shipped inside the official pi05_libero checkpoint = the stats openpi used for the pi05_libero run.
LIBERO_ASSETS = _config.AssetsConfig(assets_dir=str(CKPT / "pi05_libero/assets"), asset_id="physical-intelligence/libero")


def libero_config(base: str = "pi05_libero", repo_id: str = "physical-intelligence/libero", **overrides) -> _config.TrainConfig:
    """Official `base` config; only the dataset repo_id (e.g. a local subset) and explicit overrides change."""
    cfg = _config.get_config(base)
    data = dataclasses.replace(cfg.data, repo_id=repo_id, assets=LIBERO_ASSETS)
    return dataclasses.replace(cfg, data=data, **overrides)


def pi05_lora_model():
    """Reduced-scale candidate: openpi's LoRA variants (as in its *_low_mem_finetune configs) on the pi05_libero model."""
    from openpi.models import pi0_config

    return pi0_config.Pi0Config(
        pi05=True, action_horizon=10, discrete_state_input=False,
        paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora",
    )


def pi05_libero_lora_config(**overrides) -> _config.TrainConfig:
    m = pi05_lora_model()
    return libero_config(model=m, freeze_filter=m.get_freeze_filter(), ema_decay=None, **overrides)


# Extra config names understood by exp/eval/serve_custom.py (openpi's registry is left untouched).
CUSTOM_CONFIGS = {"pi05_libero_lora": pi05_libero_lora_config}
