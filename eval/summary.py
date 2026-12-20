import json
import statistics
from collections import Counter
from pathlib import Path


def percentile(values, fraction):
    if not values:
        return 0
    values = sorted(values)
    index = round((len(values) - 1) * fraction)
    return values[index]


rows = [
    json.loads(line)
    for line in Path("eval/traces.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
] if Path("eval/traces.jsonl").exists() else []

print("runs:", len(rows))
print("error_rate:", round(sum(r["status"] == "error" for r in rows) / len(rows), 3) if rows else 0)
latencies = [r["latency_s"] for r in rows]
print("p50_latency:", percentile(latencies, 0.50))
print("p95_latency:", percentile(latencies, 0.95))
print("mean_cost:", round(statistics.mean(r["cost_usd"] for r in rows), 5) if rows else 0)
tools = Counter(call["name"] for r in rows for call in r["tool_calls"])
print("top_tools:", tools.most_common(3))
print("routes:", Counter(r.get("route") for r in rows))
