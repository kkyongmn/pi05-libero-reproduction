"""openpi scripts/serve_policy.py (unchanged) with (a) keepalive ping disabled (see serve_policy_nokeepalive.py) and
(b) extra config names from exp/common.py::CUSTOM_CONFIGS, so checkpoints trained with our derived configs can be
served: python serve_custom.py --port P policy:checkpoint --policy.config pi05_libero_lora --policy.dir CKPT_STEP_DIR
"""

import functools
import pathlib
import runpy
import sys

import websockets.asyncio.server as _server

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from common import CUSTOM_CONFIGS  # noqa: E402
from openpi.training import config as _config  # noqa: E402

_server.serve = functools.partial(_server.serve, ping_interval=None)
_orig_get = _config.get_config
_config.get_config = lambda name: CUSTOM_CONFIGS[name]() if name in CUSTOM_CONFIGS else _orig_get(name)

script = pathlib.Path(__file__).resolve().parents[2] / "openpi/scripts/serve_policy.py"
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
