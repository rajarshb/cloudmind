[← Back to index](../README.md)

# 6.5 Topology spread constraints (the modern HA tool)

## Understanding topology spread (plain English)

**The goal:** high availability. If all 6 replicas happen to sit in one availability zone (or on one node) and that zone fails, the app is gone. You want replicas **spread evenly** across failure domains.

**How it works:** you pick a *domain* (`topologyKey`: node, zone, region) and a tolerance (`maxSkew`). **Skew** = (Pods in this domain) − (Pods in the emptiest domain). `maxSkew: 1` means domains may differ by at most 1 Pod.

**Example:** 6 Pods over 3 zones with `maxSkew: 1` → the scheduler aims for 2/2/2. If zones currently hold 2/2/1, a new Pod *must* go into the zone with 1 (placing it elsewhere would create skew 2).

**`whenUnsatisfiable`:** `DoNotSchedule` (hard: Pod stays Pending rather than violate) vs `ScheduleAnyway` (soft: just prefer balance).

**Limitations to know:** the scheduler only balances *at scheduling time*; after Pods are deleted or nodes removed, the spread can become uneven and nothing moves them (a tool called the **Descheduler** can). `matchLabelKeys: [pod-template-hash]` makes the rule count only Pods of the current revision during rollouts.


**Diagram: Topology spread example: 6 pods, 3 zones, maxSkew 1**

```mermaid
flowchart LR
  subgraph ZA["Zone A"]
    a1["web"]
    a2["web"]
  end
  subgraph ZB["Zone B"]
    b1["web"]
    b2["web"]
  end
  subgraph ZC["Zone C"]
    c1["web"]
    c2["web"]
  end
  RULE["skew = pods in domain minus minimum domain. DoNotSchedule rejects any placement making skew greater than maxSkew"] -.-> ZA
```

```yaml
topologySpreadConstraints:
- maxSkew: 1                                   # allowed difference between most and least loaded domain
  topologyKey: topology.kubernetes.io/zone
  whenUnsatisfiable: DoNotSchedule             # or ScheduleAnyway
  labelSelector: {matchLabels: {app: web}}
  matchLabelKeys: [pod-template-hash]          # isolate by revision during rollouts
  minDomains: 3                                # require ≥3 domains (DoNotSchedule only)
  nodeAffinityPolicy: Honor
  nodeTaintsPolicy: Honor
- maxSkew: 1
  topologyKey: kubernetes.io/hostname
  whenUnsatisfiable: ScheduleAnyway
  labelSelector: {matchLabels: {app: web}}
```
`skew = pods in this domain − min pods in any eligible domain`. Example 6 pods, 3 zones, maxSkew 1 → 2/2/2. Note: the scheduler **doesn't rebalance** after scale-down/disruption; use the **Descheduler** for that. Cluster-level defaults possible in scheduler config.

---

[← Previous: 6.4 Taints & tolerations (repel pods from nodes)](../06_scheduling/04_taints_and_tolerations_repel_pods_from_nodes.md) | [Index](../README.md) | [Next: 6.6 PriorityClass & preemption →](../06_scheduling/06_priorityclass_and_preemption.md)
