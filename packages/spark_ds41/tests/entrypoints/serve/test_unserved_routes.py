# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routes that no API key guards and this deployment has no use for are not served.

``/invocations`` generates text like ``/v1``, ``/generative_scoring`` runs the model and
``/scale_elastic_ep`` resets the statistics. The library behind the first is not loaded.
"""

from __future__ import annotations

import json
import subprocess
import sys

# A process of its own: another test may have loaded the library.
SCRIPT = """
import json, sys
from argparse import Namespace
from starlette.testclient import TestClient
from vllm.entrypoints.launchers.app import build_app

app = build_app(
    Namespace(
        disable_fastapi_docs=True, enable_offline_docs=False, root_path=None,
        allowed_origins=["*"], allow_credentials=False, allowed_methods=["*"],
        allowed_headers=["*"], api_key=["key"], enable_request_id_headers=False,
        enable_fault_tolerance=False, middleware=[], log_error_stack=False,
    ),
    supported_tasks=("generate",),
)
client = TestClient(app, raise_server_exceptions=False)
body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
gone = ["/invocations", "/ping", "/generative_scoring", "/scale_elastic_ep", "/is_scaling_elastic_ep"]
print(json.dumps({
    "gone": {path: client.post(path, json=body).status_code for path in gone},
    "chat": client.post("/v1/chat/completions", json=body).status_code,
    "routes": [getattr(route, "path", None) for route in app.routes],
    "library": "model_hosting_container_standards" in sys.modules,
}))
"""


def test_unguarded_routes_are_gone() -> None:
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-4000:]
    served = json.loads(result.stdout.splitlines()[-1])
    assert set(served["gone"].values()) == {404}, served["gone"]
    assert not set(served["gone"]) & set(served["routes"])
    assert not served["library"]
    # The rest is still there, and the chat API still asks for the key.
    assert {"/health", "/v1/chat/completions"} <= set(served["routes"])
    assert served["chat"] == 401
