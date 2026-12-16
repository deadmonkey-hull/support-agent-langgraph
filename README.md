# support-agent-langgraph

Customer support agent for an online store, built on LangGraph: tool calling over a
real order database, human approval before refunds and cancellations, bounded
retries, model fallback and tracing.

Work in progress.

Data: the retail domain from [tau-bench](https://github.com/sierra-research/tau-bench)
(MIT): 500 users, 1000 orders, 50 product types and the store policy.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/fetch_data.py
```
