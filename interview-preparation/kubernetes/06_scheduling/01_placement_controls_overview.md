[← Back to index](../README.md)

# 6.1 Placement controls: overview

## Understanding Pod placement (plain English)

By default the scheduler places a Pod on any node with enough free requests. Often you need **more control**: "put this on a GPU machine," "never put two replicas on the same machine," "keep these Pods spread across data centers," "keep that node for the database only."

> **Analogy: seating at a wedding.** Guests have rules: "the grandparents sit near the door" (node selector), "these two must sit together" (pod affinity), "these two must NOT sit together" (anti-affinity), "this table is reserved for the band" (taint), "spread the family evenly across all tables" (topology spread).

**Two kinds of rules:**
- **Hard (required):** if it can't be satisfied the Pod stays Pending. Used in the *filter* phase.
- **Soft (preferred):** the scheduler tries but may break the rule. Used in the *score* phase, with a weight.

**The names say `IgnoredDuringExecution`:** rules are checked **only at scheduling time**. If a node's labels change later, running Pods are *not* moved (exception: taints with `NoExecute`, which evict).

**Which tool for which need?**
| Need | Use |
|---|---|
| "Run only on nodes with a label (e.g., SSD, GPU, region)" | `nodeSelector` / node affinity |
| "Co-locate with / keep away from other Pods" | Pod affinity / anti-affinity |
| "Reserve nodes for specific workloads; keep others off" | Taints on nodes + tolerations on Pods |
| "Spread evenly across zones/nodes for HA" | `topologySpreadConstraints` (preferred modern tool) |
| "Important Pods first, evict unimportant" | PriorityClass |


**Diagram: Filter vs score controls**

```mermaid
flowchart LR
  P["Pod"] --> F["Filter: hard constraints"]
  F --> H1["nodeSelector, required node affinity"]
  F --> H2["taints vs tolerations"]
  F --> H3["required pod affinity or anti-affinity"]
  F --> H4["topologySpread DoNotSchedule"]
  F --> H5["resource requests, volumes, ports"]
  F --> S["Score: soft preferences"]
  S --> S1["preferred affinities"]
  S --> S2["topologySpread ScheduleAnyway"]
  S --> S3["LeastAllocated or MostAllocated, ImageLocality"]
```

```
 Hard (filter)                          Soft (score)
 ───────────────────────────────────    ────────────────────────────────
 nodeName                               preferredDuringScheduling... (node affinity)
 nodeSelector                           preferred pod (anti-)affinity
 requiredDuringScheduling... nodeAff.   topologySpread whenUnsatisfiable: ScheduleAnyway
 required pod (anti-)affinity           image locality, balanced allocation
 taints (NoSchedule) vs tolerations
 topologySpread DoNotSchedule
 resource requests fit, volume zone/topology, ports
```
`IgnoredDuringExecution` in the names: rules apply **only at scheduling time**; a later label change does not evict the pod (except taints with `NoExecute`).

---

[← Previous: Check yourself (Part 5)](../05_config_secrets_resources/06_check_yourself_part_5.md) | [Index](../README.md) | [Next: 6.2 nodeSelector & node affinity →](../06_scheduling/02_nodeselector_and_node_affinity.md)
