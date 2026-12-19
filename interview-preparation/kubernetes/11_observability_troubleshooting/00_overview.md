[← Back to index](../README.md)

# Part 11: Observability & Troubleshooting

## Observability in plain English

**Observability** = being able to understand what a system is doing **from the outside** by looking at the data it produces. There are three kinds of data ("the three pillars"):
| Pillar | Question it answers | Example |
|---|---|---|
| **Metrics** | *How much / how often / how fast?* (numbers over time) | CPU 70%, 300 requests/s, 2% errors |
| **Logs** | *What exactly happened?* (text events) | "payment 42 failed: card declined" |
| **Traces** | *Where did the time go across services?* (a request's journey) | API 20 ms → auth 5 ms → DB 180 ms |
Use metrics to **detect** a problem, traces to **locate** it, logs to **explain** it.

---

[← Previous: Check yourself (Parts 9-10)](../10_security/07_check_yourself_parts_9_10.md) | [Index](../README.md) | [Next: 11.1 Observability stack →](../11_observability_troubleshooting/01_observability_stack.md)
