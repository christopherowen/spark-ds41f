# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SageMaker routes are not served and their library is not loaded.

``/invocations`` generates text like ``/v1`` but is outside the paths an API key guards.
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
print(json.dumps({
    "invocations": client.post("/invocations", json=body).status_code,
    "ping": client.get("/ping").status_code,
    "chat": client.post("/v1/chat/completions", json=body).status_code,
    "routes": [getattr(route, "path", None) for route in app.routes],
    "library": "model_hosting_container_standards" in sys.modules,
}))
"""


def test_the_sagemaker_routes_are_gone() -> None:
    result = subprocess.run(
        [sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-4000:]
    served = json.loads(result.stdout.splitlines()[-1])
    assert (served["invocations"], served["ping"]) == (404, 404)
    assert not {"/invocations", "/ping"} & set(served["routes"])
    assert not served["library"]
    # The rest is still there, and the chat API still asks for the key.
    assert {"/health", "/v1/chat/completions"} <= set(served["routes"])
    assert served["chat"] == 401
