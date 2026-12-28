"""Run openpi's scripts/serve_policy.py unchanged, except the websocket keepalive ping is disabled.

Why: the server runs inference synchronously inside its asyncio loop; on CPU one inference takes 12-20 s, and with two
clients per server the second client's ping waits >20 s (websockets default ping_timeout) -> the connection is closed
with 1011 and the official LIBERO client counts the episode as a failure. Disabling the ping only changes transport,
not the policy. Usage: python serve_policy_nokeepalive.py <serve_policy.py args...>
"""

import functools
import pathlib
import runpy
import sys

import websockets.asyncio.server as _server

_server.serve = functools.partial(_server.serve, ping_interval=None)

script = pathlib.Path(__file__).resolve().parents[2] / "openpi/scripts/serve_policy.py"
sys.argv = [str(script), *sys.argv[1:]]
runpy.run_path(str(script), run_name="__main__")
