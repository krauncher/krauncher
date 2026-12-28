# Copyright (c) 2026 Ilya Sergeev. Licensed under the MIT License.

"""new_host=: the task always gets a newly rented host."""

import pytest
from test_labels import _decorated, _submit_bodies


def test_the_flag_is_sent():
    (body,) = _submit_bodies(lambda c: _decorated(c, new_host=True)(x=1))
    assert body["requirements"]["new_host"] is True


@pytest.mark.parametrize("opts", [{}, {"new_host": False}])
def test_unset_sends_no_field(opts):
    (body,) = _submit_bodies(lambda c: _decorated(c, **opts)(x=1))
    assert "new_host" not in body["requirements"]


def test_in_a_group_only_the_flagged_member_carries_it():
    handles = []

    async def call(c):
        plain, own = _decorated(c), _decorated(c, new_host=True)
        grp = await c.group(plain, own)
        handles.append(await grp.submit(plain, x=1))
        handles.append(await grp.submit(own, x=1))

    first, second = _submit_bodies(call)
    assert "new_host" not in first["requirements"]
    assert second["requirements"]["new_host"] is True
    assert first["group_id"] == second["group_id"]
    # the flagged task's host is not logged as a move of the group
    assert handles[0]._group_id == first["group_id"] and handles[1]._group_id is None


def test_run_code_takes_the_flag():
    (body,) = _submit_bodies(lambda c: c.run_code("y = 1", outputs=["y"], new_host=True))
    assert body["requirements"]["new_host"] is True
