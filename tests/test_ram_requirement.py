# Copyright (c) 2026 Ilya Sergeev. Licensed under the MIT License.

"""ram_gb= / KRAUNCHER_RAM_GB: the system RAM requirement sent to the broker."""

import pytest
from test_labels import _decorated, _submit_bodies


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv("KRAUNCHER_RAM_GB", raising=False)
    monkeypatch.delenv("CAS_RAM_GB", raising=False)


def test_decorator_value_is_sent_as_is():
    (body,) = _submit_bodies(lambda c: _decorated(c, ram_gb=64)(x=1))
    assert body["requirements"]["min_ram_gb"] == 64


def test_unset_sends_no_field():
    (body,) = _submit_bodies(lambda c: _decorated(c)(x=1))
    assert "min_ram_gb" not in body["requirements"]


@pytest.mark.parametrize("opts", [{}, {"ram_gb": 64}])
def test_env_overrides_the_decorator(monkeypatch, opts):
    monkeypatch.setenv("KRAUNCHER_RAM_GB", "128")
    (body,) = _submit_bodies(lambda c: _decorated(c, **opts)(x=1))
    assert body["requirements"]["min_ram_gb"] == 128


def test_group_uses_the_largest_requirement():
    async def call(c):
        small, big = _decorated(c), _decorated(c, ram_gb=96)
        grp = await c.group(small, big)
        await grp.submit(small, x=1)

    (body,) = _submit_bodies(call)
    assert body["requirements"]["min_ram_gb"] == 96
