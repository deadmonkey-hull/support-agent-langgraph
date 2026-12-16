"""Download the tau-bench retail data (users, orders, products, policy) into data/."""

import sys
import urllib.request
from pathlib import Path

# pinned so the numbers in the readme stay reproducible
COMMIT = "59a200c6d575d595120f1cb70fea53cef0632f6b"
BASE = f"https://raw.githubusercontent.com/sierra-research/tau-bench/{COMMIT}/tau_bench/envs/retail"
FILES = {
    "data/users.json": "users.json",
    "data/orders.json": "orders.json",
    "data/products.json": "products.json",
    "wiki.md": "policy.md",
    "tasks_test.py": "tasks_test.py",
}


def main(out_dir: str = "data") -> None:
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    for src, dst in FILES.items():
        target = out / dst
        if target.exists():
            continue
        print(f"fetching {src}")
        urllib.request.urlretrieve(f"{BASE}/{src}", target)
    print(f"done, files in {out}/")


if __name__ == "__main__":
    main(*sys.argv[1:])
