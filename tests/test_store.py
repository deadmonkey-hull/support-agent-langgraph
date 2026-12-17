import json
from pathlib import Path

import pytest

from agent.store import Store

DATA = Path(__file__).parent.parent / "data"
pytestmark = pytest.mark.skipif(
    not (DATA / "orders.json").exists(), reason="run scripts/fetch_data.py first"
)


@pytest.fixture(scope="module")
def base():
    return Store.load(DATA)


@pytest.fixture
def store(base):
    return base.copy()


def _order_with_status(store, status):
    return next(o for o in store.orders.values() if o["status"] == status)


def test_lookup_by_email_and_name_zip(store):
    uid, user = next(iter(store.users.items()))
    assert store.find_user_id_by_email(user["email"].upper()) == uid
    name = user["name"]
    found = store.find_user_id_by_name_zip(
        name["first_name"], name["last_name"], user["address"]["zip"]
    )
    assert found == uid
    assert store.find_user_id_by_email("nobody@example.com").startswith("Error")


def test_cancel_only_pending(store):
    delivered = _order_with_status(store, "delivered")
    res = store.cancel_pending_order(delivered["order_id"], "no longer needed")
    assert res.startswith("Error")

    pending = _order_with_status(store, "pending")
    assert store.cancel_pending_order(pending["order_id"], "because").startswith("Error")
    res = json.loads(store.cancel_pending_order(pending["order_id"], "ordered by mistake"))
    assert res["status"] == "cancelled"
    assert res["payment_history"][-1]["transaction_type"] == "refund"


def test_return_requires_original_payment_or_gift_card(store):
    order = _order_with_status(store, "delivered")
    user = store.users[order["user_id"]]
    original = order["payment_history"][0]["payment_method_id"]
    others = [
        pid
        for pid, pm in user["payment_methods"].items()
        if pid != original and pm["source"] != "gift_card"
    ]
    item = order["items"][0]["item_id"]
    if others:
        assert store.return_delivered_order_items(order["order_id"], [item], others[0]).startswith(
            "Error"
        )
    res = json.loads(store.return_delivered_order_items(order["order_id"], [item], original))
    assert res["status"] == "return requested"


def test_copy_is_independent(base):
    s = base.copy()
    before = base.state_hash()
    order = _order_with_status(s, "pending")
    s.cancel_pending_order(order["order_id"], "no longer needed")
    assert base.state_hash() == before
    assert s.state_hash() != before
