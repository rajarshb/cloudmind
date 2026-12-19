[← Back to index](../README.md)

# 6.6 PriorityClass & preemption

**In plain English:** a **PriorityClass** gives Pods a numeric importance. The scheduler schedules higher-priority Pods first. If a high-priority Pod doesn't fit anywhere, the scheduler may **preempt** (evict) lower-priority Pods on some node to make room, letting critical workloads win when the cluster is full.

**Risks:** cascades of preemptions, "priority inversion" confusion, and low-priority batch work being killed repeatedly. Keep the number of classes small and clearly documented. The built-in `system-cluster-critical` and `system-node-critical` classes protect core components.

**A clever trick (headroom Pods):** run low-priority "placeholder" Pods that reserve spare capacity. When real Pods arrive they instantly preempt the placeholders, so you get immediate capacity without waiting minutes for new nodes; the autoscaler then replaces the lost placeholders.


**Diagram: Preemption sequence**

```mermaid
sequenceDiagram
  participant H as High priority pod
  participant S as Scheduler
  participant L as Low priority pods on node X
  H->>S: Pending, no node fits
  S->>S: PostFilter picks node X and victims
  S->>L: delete victims gracefully
  S->>H: set nominatedNodeName X
  S->>H: bind once resources are free
```

```yaml
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata: {name: high-priority}
value: 100000                      # system-cluster-critical = 2000000000, system-node-critical = 2000001000
globalDefault: false
preemptionPolicy: PreemptLowerPriority     # or Never (priority for queue ordering only)
```
If a high-priority pod can't fit, scheduler finds a node where **evicting lower-priority pods** (respecting PDB best-effort, graceful termination) makes it fit → sets `nominatedNodeName`. Priority affects queue order, preemption victim choice, and kubelet eviction ordering. **Risk**: preemption storms/cascades; priority inversion; use few well-defined classes. Pause-pod "headroom" trick: low-priority placeholder pods keep spare capacity that real pods preempt instantly (avoids autoscaler delay).

---

[← Previous: 6.5 Topology spread constraints (the modern HA tool)](../06_scheduling/05_topology_spread_constraints_the_modern_ha_tool.md) | [Index](../README.md) | [Next: 6.7 Other scheduling topics →](../06_scheduling/07_other_scheduling_topics.md)
