[← Back to index](../README.md)

# 7.3 Cluster Autoscaler (CA)

**In plain English:** the Cluster Autoscaler (CA) adds or removes **nodes**.
- **Scale up:** when Pods are `Pending` because no node has room, CA *simulates* "if I added a node from node-group X, would these Pods fit?" and, if so, asks the cloud to grow that group (AWS Auto Scaling Group, GCP MIG, Azure VMSS).
- **Scale down:** a node whose Pods use under ~50% of its capacity (by requests) for ~10 minutes, and whose Pods can all move elsewhere, is drained and removed.
**Things that block scale-down:** Pods with local storage, Pods not owned by a controller, strict PodDisruptionBudgets, Pods annotated `safe-to-evict: "false"`, tough affinity rules. **Limitation:** CA works with predefined **node groups** (fixed machine types per group), so it can't always pick the ideal machine size.


**Diagram: Cluster Autoscaler up and down**

```mermaid
flowchart TD
  U["Unschedulable pods"] --> SIM["CA simulates adding a node per node group"]
  SIM --> EXP["Expander picks group: random, least-waste, priority, price"]
  EXP --> CLOUD["Grow ASG, MIG or VMSS"] --> NODE["Node joins, pods scheduled"]
  LOW["Node under 50 percent requested for 10 min"] --> MOVE{"All pods movable?"}
  MOVE -->|"yes"| DEL["Drain and delete node"]
  MOVE -->|"no"| KEEP["Keep: local storage, strict PDB, safe-to-evict false"]
```

Scale **up**: Pods unschedulable due to resources → CA simulates adding a node from each node group → picks via expander (`random`, `least-waste`, `priority`, `price`) → asks cloud API to grow ASG/MIG/VMSS.
Scale **down**: node utilization (requests-based) < **50 %** for **10 min** (`--scale-down-unneeded-time`) and all pods movable → drain/delete.
Blockers: pods with local storage, `cluster-autoscaler.kubernetes.io/safe-to-evict: "false"`, restrictive PDBs, pods not controller-managed, node affinity that prevents rescheduling, kube-system pods without PDB. Works at **node-group granularity** (pre-defined instance types per group).

---

[← Previous: 7.2 VPA (Vertical Pod Autoscaler)](../07_autoscaling/02_vpa_vertical_pod_autoscaler.md) | [Index](../README.md) | [Next: 7.4 Karpenter (AWS-origin, now also other clouds) →](../07_autoscaling/04_karpenter_aws_origin_now_also_other_clouds.md)
