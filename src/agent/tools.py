"""LangChain tools over a Store instance.

Tools are built per conversation (closure over the store) so parallel evaluation runs
never share state.
"""

import ast
import operator

from langchain_core.tools import StructuredTool

from agent.store import Store

# tools that change the database. These go through self-check and human approval.
WRITE_TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
    "modify_user_address",
}

DESCRIPTIONS = {
    "find_user_id_by_email": "Find a user id by email address.",
    "find_user_id_by_name_zip": "Find a user id by first name, last name and zip code.",
    "get_user_details": "Profile of a user: name, address, email, payment methods, orders.",
    "get_order_details": "Status, items, address, fulfillment and payments of an order. "
    "Order ids look like '#W0000000'.",
    "get_product_details": "Product with all its variants (item ids, options, price, "
    "availability). Takes a product id, not an item id.",
    "list_all_product_types": "Names and product ids of all 50 product types in the store.",
    "cancel_pending_order": "Cancel a pending order. reason must be 'no longer needed' or "
    "'ordered by mistake'. Refund goes to the original payment methods.",
    "modify_pending_order_address": "Change the shipping address of a pending order.",
    "modify_pending_order_items": "Swap items of a pending order for other variants of the "
    "same product. Can be done once per order, pass all items in one call. The price "
    "difference is charged or refunded to payment_method_id.",
    "modify_pending_order_payment": "Change the payment method of a pending order.",
    "return_delivered_order_items": "Request a return of items of a delivered order. Refund "
    "goes to the original payment method or to a gift card.",
    "exchange_delivered_order_items": "Request an exchange of delivered items for other "
    "variants of the same product. Once per order, pass all items in one call.",
    "modify_user_address": "Change the default address of a user.",
}

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression with + - * / and parentheses, e.g. prices."""
    try:
        return str(round(_eval(ast.parse(expression, mode="eval")), 2))
    except (ValueError, SyntaxError, ZeroDivisionError) as e:
        return f"Error: {e}"


def build_tools(store: Store) -> list[StructuredTool]:
    tools = [
        StructuredTool.from_function(getattr(store, name), name=name, description=desc)
        for name, desc in DESCRIPTIONS.items()
    ]
    tools.append(StructuredTool.from_function(calculate))
    return tools
