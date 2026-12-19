[← Back to index](../README.md)

# 12.6 Cost & capacity (FinOps)

**Diagram: Handling a spot instance interruption**

```mermaid
sequenceDiagram
  participant Cloud
  participant NTH as Node termination handler
  participant K as Kubernetes
  participant P as Pods
  Cloud->>NTH: spot interruption notice about 2 minutes
  NTH->>K: cordon and drain the node
  K->>P: graceful termination, PDB honored
  K->>K: scheduler places replacements elsewhere
  Cloud->>Cloud: node is reclaimed
```


**In plain English (FinOps):** cloud bills are mostly **nodes** and **data transfer**. Levers: **right-size requests** (over-requested Pods waste nodes), use **spot instances** for fault-tolerant work, let **Karpenter** consolidate nodes, **scale non-production to zero** after hours, avoid costly **cross-zone traffic**, trim **log/metric volume**, and watch idle disks and NAT gateway charges.
**Capacity planning rule of thumb:** to survive the loss of one of three availability zones, each zone should run at **no more than ~66%** utilization (so the other two can absorb the third's load). Don't rely on the autoscaler *during* a failure: provision headroom beforehand ("static stability").

- Right-size requests (VPA recommendations, Goldilocks), **requests drive cost** (scheduler bin-packing + node count), overcommit via limits > requests carefully.
- Spot/preemptible for stateless/fault-tolerant (diversify instance types, PDBs, graceful-termination handling ≈ 2 min AWS notice, Node Termination Handler).
- Karpenter consolidation, scale-to-zero (KEDA) for dev, scheduled scale-down for non-prod, Graviton/ARM (multi-arch images), reduce DaemonSet tax, cross-AZ traffic costs (topology-aware routing / `trafficDistribution: PreferClose`), NAT gateway costs (VPC endpoints), log/metric cardinality costs, storage class tiers, idle PVs.
- Tools: Kubecost/OpenCost, cloud cost allocation by labels, showback/chargeback.
- Capacity planning: N+1/N+2 AZ failure headroom (lose 1 of 3 AZs → need ≥ 50% extra to run at 100%... e.g. each AZ ≤ 66% utilized to survive one AZ loss), max pods per node, IP address space, API server/etcd limits, quota per namespace.

---

[← Previous: 12.5 CRDs, Operators, controller-runtime](../12_operations/05_crds_operators_controller_runtime.md) | [Index](../README.md) | [Next: 12.7 Managed Kubernetes quick facts (EKS / GKE / AKS) →](../12_operations/07_managed_kubernetes_quick_facts_eks_gke_aks.md)
