[← Back to index](../README.md)

# 14.1 "Which controller?" decision flow

**Diagram: Which controller?**

```mermaid
flowchart TD
  Q["Workload"] --> A{"One per node?"}
  A -->|"yes"| DS["DaemonSet"]
  A -->|"no"| B{"Run to completion?"}
  B -->|"yes, once"| J["Job"]
  B -->|"yes, scheduled"| CJ["CronJob"]
  B -->|"no"| C{"Stable identity or storage?"}
  C -->|"yes"| SS["StatefulSet"]
  C -->|"no"| DP["Deployment plus HPA and PDB"]
```

```
 Need one pod per node?         → DaemonSet
 Run to completion?             → Job (once) / CronJob (scheduled)
 Needs stable identity/storage? → StatefulSet
 Otherwise stateless            → Deployment (+ HPA, PDB)
```

---

[← Previous: Part 14 Overview](../14_cheat_sheets/00_overview.md) | [Index](../README.md) | [Next: 14.2 "Why is my pod not X?" quick map →](../14_cheat_sheets/02_why_is_my_pod_not_x_quick_map.md)
