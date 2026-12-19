[← Back to index](../README.md)

# 6.3 Pod affinity / anti-affinity

**In plain English:** rules about **other Pods**, not about node labels.
- **Pod affinity:** "place me near Pods labeled X" (e.g., the web Pod near its Redis cache to lower latency).
- **Pod anti-affinity:** "place me **away** from Pods labeled X" (e.g., spread the replicas of one app across different nodes, so a single node failure cannot take them all down).

**What is `topologyKey`?** It defines **what "near" or "away" means**: `kubernetes.io/hostname` = same/different *node*; `topology.kubernetes.io/zone` = same/different *availability zone*. Required anti-affinity by zone with 3 replicas but only 2 zones would leave one replica unschedulable.

**Watch out:** required pod anti-affinity is computationally heavy on big clusters, and "required" makes Pods Pending if you lack capacity. For most spreading needs, **topologySpreadConstraints (§6.5) is the better tool.**

```yaml
affinity:
  podAntiAffinity:                              # "spread my replicas"
    requiredDuringSchedulingIgnoredDuringExecution:
    - labelSelector: {matchLabels: {app: web}}
      topologyKey: kubernetes.io/hostname       # no two web pods on the same node
    # topologyKey: topology.kubernetes.io/zone → at most one per ZONE (limits replicas ≤ #zones with "required")
  podAffinity:                                  # "co-locate with cache"
    preferredDuringSchedulingIgnoredDuringExecution:
    - weight: 100
      podAffinityTerm:
        labelSelector: {matchLabels: {app: redis}}
        topologyKey: kubernetes.io/hostname
```
- **topologyKey** defines the "domain" (node, zone, rack). Every node must carry that label.
- Required anti-affinity is **O(pods²)** expensive in big clusters; prefer **topologySpreadConstraints**.
- Extra fields: `namespaceSelector`, `matchLabelKeys` / `mismatchLabelKeys` (so rolling updates don't compare against old-revision pods).

---

[← Previous: 6.2 nodeSelector & node affinity](../06_scheduling/02_nodeselector_and_node_affinity.md) | [Index](../README.md) | [Next: 6.4 Taints & tolerations (repel pods from nodes) →](../06_scheduling/04_taints_and_tolerations_repel_pods_from_nodes.md)
