"""Read tau-bench retail tasks from data/tasks_test.py without importing tau-bench.

The file is Python source with Task(...)/Action(...) calls and literal arguments, so it
is parsed with ast and never executed.
"""

import ast
from pathlib import Path


def _value(node):
    if isinstance(node, ast.Call):
        return {kw.arg: _value(kw.value) for kw in node.keywords}
    if isinstance(node, ast.List):
        return [_value(e) for e in node.elts]
    return ast.literal_eval(node)


def load_tasks(path: Path) -> list[dict]:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.List):
            return [_value(e) for e in node.value.elts]
    raise ValueError(f"no task list found in {path}")
