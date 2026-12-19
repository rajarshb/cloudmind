[← Back to index](../README.md)

# 7.4 Karpenter (AWS-origin, now also other clouds)

**In plain English:** Karpenter is a newer node autoscaler that **skips node groups**. It looks at the pending Pods' requirements (CPU, memory, GPU, zone, architecture, spot or on-demand) and **creates the best-fitting machine directly** through the cloud API, often within a minute. It also **consolidates**: replaces several lightly used nodes with fewer or cheaper ones, and replaces drifted or expired nodes. It relies on accurate Pod requests and PodDisruptionBudgets.


**Diagram: Karpenter model**

```mermaid
flowchart LR
  PP["Pending pods with requirements"] --> K["Karpenter controller"]
  NP["NodePool: constraints, limits, disruption budgets"] --> K
  NC["NodeClass: AMI, subnets, security groups"] --> K
  K -->|"direct fleet API call: right-sized instance"| NODE["New node"]
  K -->|"consolidation, drift, expiry"| REPL["Replace or delete nodes"]
```

Provisions **right-sized nodes directly** (EC2 Fleet API) from pending pod requirements; no node groups. Core CRDs: `NodePool` (constraints, limits, disruption budgets, expireAfter), `NodeClass` (cloud-specific: AMI, subnets, SGs, instance profile). Consolidation (replace/delete underutilized nodes), spot handling, drift detection. Faster (~seconds to a minute) and more cost-efficient than CA; requires well-specified pod **requests** and PDBs.

---

[← Previous: 7.3 Cluster Autoscaler (CA)](../07_autoscaling/03_cluster_autoscaler_ca.md) | [Index](../README.md) | [Next: 7.5 KEDA (event-driven autoscaling) →](../07_autoscaling/05_keda_event_driven_autoscaling.md)
