"""In-memory retail database with the operations the agent is allowed to perform.

Semantics follow the tau-bench retail domain so that its tasks can be used for
evaluation: same validation rules and the same resulting state. Every method returns
a string, because that is what the model sees; errors start with "Error:".
"""

import copy
import hashlib
import json
from pathlib import Path

CANCEL_REASONS = ("no longer needed", "ordered by mistake")


class Store:
    def __init__(self, users: dict, orders: dict, products: dict):
        self.users = users
        self.orders = orders
        self.products = products

    @classmethod
    def load(cls, data_dir: Path) -> "Store":
        def read(name):
            return json.loads((data_dir / name).read_text())

        return cls(read("users.json"), read("orders.json"), read("products.json"))

    def copy(self) -> "Store":
        return Store(*copy.deepcopy((self.users, self.orders, self.products)))

    def state_hash(self) -> str:
        blob = json.dumps([self.users, self.orders, self.products], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    # ---- read ----

    def find_user_id_by_email(self, email: str) -> str:
        for uid, u in self.users.items():
            if u["email"].lower() == email.lower():
                return uid
        return "Error: user not found"

    def find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str) -> str:
        for uid, u in self.users.items():
            name = u["name"]
            if (
                name["first_name"].lower() == first_name.lower()
                and name["last_name"].lower() == last_name.lower()
                and u["address"]["zip"] == zip
            ):
                return uid
        return "Error: user not found"

    def get_user_details(self, user_id: str) -> str:
        if user_id not in self.users:
            return "Error: user not found"
        return json.dumps(self.users[user_id])

    def get_order_details(self, order_id: str) -> str:
        if order_id not in self.orders:
            return "Error: order not found"
        return json.dumps(self.orders[order_id])

    def get_product_details(self, product_id: str) -> str:
        if product_id not in self.products:
            return "Error: product not found"
        return json.dumps(self.products[product_id])

    def list_all_product_types(self) -> str:
        names = {p["name"]: pid for pid, p in self.products.items()}
        return json.dumps(dict(sorted(names.items())))

    # ---- helpers ----

    def _payment_method(self, order: dict, payment_method_id: str) -> dict | None:
        return self.users[order["user_id"]]["payment_methods"].get(payment_method_id)

    @staticmethod
    def _has_items(order: dict, item_ids: list[str]) -> bool:
        existing = [i["item_id"] for i in order["items"]]
        return all(item_ids.count(i) <= existing.count(i) for i in item_ids)

    def _price_diff(self, order: dict, item_ids: list[str], new_item_ids: list[str]):
        """Returns (diff, error)."""
        if len(item_ids) != len(new_item_ids):
            return 0.0, "Error: the number of items to be exchanged should match"
        diff = 0.0
        for old_id, new_id in zip(item_ids, new_item_ids, strict=True):
            item = next(i for i in order["items"] if i["item_id"] == old_id)
            variants = self.products[item["product_id"]]["variants"]
            if new_id not in variants or not variants[new_id]["available"]:
                return 0.0, f"Error: new item {new_id} not found or available"
            diff += variants[new_id]["price"] - item["price"]
        return diff, None

    # ---- write ----

    def cancel_pending_order(self, order_id: str, reason: str) -> str:
        order = self.orders.get(order_id)
        if order is None:
            return "Error: order not found"
        if order["status"] != "pending":
            return "Error: non-pending order cannot be cancelled"
        if reason not in CANCEL_REASONS:
            return "Error: invalid reason"

        refunds = []
        for p in order["payment_history"]:
            refunds.append(
                {
                    "transaction_type": "refund",
                    "amount": p["amount"],
                    "payment_method_id": p["payment_method_id"],
                }
            )
            if "gift_card" in p["payment_method_id"]:
                pm = self._payment_method(order, p["payment_method_id"])
                pm["balance"] = round(pm["balance"] + p["amount"], 2)
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        order["payment_history"].extend(refunds)
        return json.dumps(order)

    def modify_pending_order_address(
        self,
        order_id: str,
        address1: str,
        address2: str,
        city: str,
        state: str,
        country: str,
        zip: str,
    ) -> str:
        order = self.orders.get(order_id)
        if order is None:
            return "Error: order not found"
        if order["status"] != "pending":
            return "Error: non-pending order cannot be modified"
        order["address"] = {
            "address1": address1,
            "address2": address2,
            "city": city,
            "state": state,
            "country": country,
            "zip": zip,
        }
        return json.dumps(order)

    def modify_pending_order_items(
        self,
        order_id: str,
        item_ids: list[str],
        new_item_ids: list[str],
        payment_method_id: str,
    ) -> str:
        order = self.orders.get(order_id)
        if order is None:
            return "Error: order not found"
        if order["status"] != "pending":
            return "Error: non-pending order cannot be modified"
        if not self._has_items(order, item_ids):
            return "Error: some item not found"
        diff, err = self._price_diff(order, item_ids, new_item_ids)
        if err:
            return err
        pm = self._payment_method(order, payment_method_id)
        if pm is None:
            return "Error: payment method not found"
        if pm["source"] == "gift_card" and pm["balance"] < diff:
            return "Error: insufficient gift card balance to pay for the new item"

        order["payment_history"].append(
            {
                "transaction_type": "payment" if diff > 0 else "refund",
                "amount": abs(diff),
                "payment_method_id": payment_method_id,
            }
        )
        if pm["source"] == "gift_card":
            pm["balance"] = round(pm["balance"] - diff, 2)
        for old_id, new_id in zip(item_ids, new_item_ids, strict=True):
            item = next(i for i in order["items"] if i["item_id"] == old_id)
            variant = self.products[item["product_id"]]["variants"][new_id]
            item.update(item_id=new_id, price=variant["price"], options=variant["options"])
        order["status"] = "pending (item modified)"
        return json.dumps(order)

    def modify_pending_order_payment(self, order_id: str, payment_method_id: str) -> str:
        order = self.orders.get(order_id)
        if order is None:
            return "Error: order not found"
        if order["status"] != "pending":
            return "Error: non-pending order cannot be modified"
        pm = self._payment_method(order, payment_method_id)
        if pm is None:
            return "Error: payment method not found"
        history = order["payment_history"]
        if len(history) > 1 or history[0]["transaction_type"] != "payment":
            return "Error: there should be exactly one payment for a pending order"
        old_id = history[0]["payment_method_id"]
        if old_id == payment_method_id:
            return "Error: the new payment method should be different from the current one"
        amount = history[0]["amount"]
        if pm["source"] == "gift_card" and pm["balance"] < amount:
            return "Error: insufficient gift card balance to pay for the order"

        history.extend(
            [
                {
                    "transaction_type": "payment",
                    "amount": amount,
                    "payment_method_id": payment_method_id,
                },
                {"transaction_type": "refund", "amount": amount, "payment_method_id": old_id},
            ]
        )
        if pm["source"] == "gift_card":
            pm["balance"] = round(pm["balance"] - amount, 2)
        if "gift_card" in old_id:
            old = self._payment_method(order, old_id)
            old["balance"] = round(old["balance"] + amount, 2)
        return json.dumps(order)

    def return_delivered_order_items(
        self, order_id: str, item_ids: list[str], payment_method_id: str
    ) -> str:
        order = self.orders.get(order_id)
        if order is None:
            return "Error: order not found"
        if order["status"] != "delivered":
            return "Error: non-delivered order cannot be returned"
        if self._payment_method(order, payment_method_id) is None:
            return "Error: payment method not found"
        original = order["payment_history"][0]["payment_method_id"]
        if "gift_card" not in payment_method_id and payment_method_id != original:
            return (
                "Error: payment method should be either the original payment method or a gift card"
            )
        if not self._has_items(order, item_ids):
            return "Error: some item not found"
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = payment_method_id
        return json.dumps(order)

    def exchange_delivered_order_items(
        self,
        order_id: str,
        item_ids: list[str],
        new_item_ids: list[str],
        payment_method_id: str,
    ) -> str:
        order = self.orders.get(order_id)
        if order is None:
            return "Error: order not found"
        if order["status"] != "delivered":
            return "Error: non-delivered order cannot be exchanged"
        if not self._has_items(order, item_ids):
            return "Error: some item not found"
        diff, err = self._price_diff(order, item_ids, new_item_ids)
        if err:
            return err
        diff = round(diff, 2)
        pm = self._payment_method(order, payment_method_id)
        if pm is None:
            return "Error: payment method not found"
        if pm["source"] == "gift_card" and pm["balance"] < diff:
            return "Error: insufficient gift card balance to pay for the price difference"
        order["status"] = "exchange requested"
        order["exchange_items"] = sorted(item_ids)
        order["exchange_new_items"] = sorted(new_item_ids)
        order["exchange_payment_method_id"] = payment_method_id
        order["exchange_price_difference"] = diff
        return json.dumps(order)

    def modify_user_address(
        self,
        user_id: str,
        address1: str,
        address2: str,
        city: str,
        state: str,
        country: str,
        zip: str,
    ) -> str:
        if user_id not in self.users:
            return "Error: user not found"
        self.users[user_id]["address"] = {
            "address1": address1,
            "address2": address2,
            "city": city,
            "state": state,
            "country": country,
            "zip": zip,
        }
        return json.dumps(self.users[user_id])
