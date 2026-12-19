# Copyright (c) 2026 Ilya Sergeev. Licensed under the MIT License.

"""labels=: free-form task metadata sent to the broker with the task."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from krauncher import KrauncherClient
from krauncher.analyzer import classify_explicit


def _submit_bodies(make_call) -> list[dict]:
    """Run *make_call(client)* with the analysis and POST /tasks faked; return
    the request bodies posted to the broker."""
    client = KrauncherClient(api_key="cas_test", broker_url="http://broker:8000")
    client._classify = AsyncMock(return_value=classify_explicit(16))
    bodies: list[dict] = []

    async def fake_post(url, *, json=None, headers=None):
        bodies.append(json or {})
        resp = MagicMock(spec=httpx.Response)
        resp.status_code = 201
        resp.json.return_value = {"task_id": "abc-123", "status": "queued"}
        return resp

    session = AsyncMock()
    session.__aenter__.return_value = session
    session.__aexit__.return_value = False
    session.post = fake_post

    async def run():
        with patch("krauncher.KrauncherClient.httpx.AsyncClient", return_value=session):
            await make_call(client)

    asyncio.run(run())
    return bodies


def _decorated(client, **opts):
    with patch("krauncher.KrauncherClient.serialize_function", return_value=("def main(): pass", "main")):
        @client.task(vram_gb=16, **opts)
        def fn(x):
            return x
    return fn


def test_decorator_labels_reach_the_broker():
    labels = {"run": "sweep-3", "calibration_series": 129}
    (body,) = _submit_bodies(lambda c: _decorated(c, labels=labels)(x=1))
    assert body["labels"] == labels
    assert "labels" not in body["payload"]  # not part of the E2E payload


def test_no_labels_no_field():
    (body,) = _submit_bodies(lambda c: _decorated(c)(x=1))
    assert "labels" not in body


def test_run_code_passes_labels():
    (body,) = _submit_bodies(lambda c: c.run_code("y = 1", labels={"run": "cell"}))
    assert body["labels"] == {"run": "cell"}


def test_decorator_options_carry_labels_for_groups():
    client = KrauncherClient(api_key="cas_test", broker_url="http://broker:8000")
    fn = _decorated(client, labels={"run": "g"})
    assert fn._krauncher_options["labels"] == {"run": "g"}


def test_keep_warm_reaches_the_broker_only_when_set():
    (body,) = _submit_bodies(lambda c: _decorated(c, keep_warm_sec=300)(x=1))
    assert body["keep_warm_sec"] == 300
    (body,) = _submit_bodies(lambda c: _decorated(c)(x=1))
    assert "keep_warm_sec" not in body
    (body,) = _submit_bodies(lambda c: c.run_code("y = 1", keep_warm_sec=120))
    assert body["keep_warm_sec"] == 120
