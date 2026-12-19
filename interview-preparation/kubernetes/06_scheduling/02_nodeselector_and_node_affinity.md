[← Back to index](../README.md)

# 6.2 nodeSelector & node affinity

**In plain English:** nodes carry **labels** (like `disktype=ssd`, `topology.kubernetes.io/zone=us-east-1a`, `node.kubernetes.io/instance-type=m5.large`). A Pod can say "I must/prefer to run on nodes whose labels match this."
- **`nodeSelector`**: the simplest form: exact key=value matches.
- **Node affinity**: the richer form: operators (`In`, `NotIn`, `Exists`, `Gt`, `Lt`), multiple conditions, and **required vs preferred** with weights.
**Reading the AND/OR logic:** several `nodeSelectorTerms` are ORed; several expressions *inside one term* are ANDed.
**Everyday uses:** run on GPU nodes; stay in a given zone or architecture (arm64/amd64); prefer cheap spot nodes but allow on-demand.

```yaml
spec:
  nodeSelector: {disktype: ssd}                 # simple equality
  affinity:
    nodeAffinity:
      requiredDuringSchedulingIgnoredDuringExecution:
        nodeSelectorTerms:                      # terms are ORed; expressions within a term are ANDed
        - matchExpressions:
          - {key: topology.kubernetes.io/zone, operator: In, values: [us-east-1a, us-east-1b]}
          - {key: node.kubernetes.io/instance-type, operator: NotIn, values: [t3.micro]}
      preferredDuringSchedulingIgnoredDuringExecution:
      - weight: 80                              # 1-100, summed into score
        preference:
          matchExpressions: [{key: node-pool, operator: In, values: [spot]}]
```
Operators: `In, NotIn, Exists, DoesNotExist, Gt, Lt`. Well-known labels: `kubernetes.io/hostname`, `kubernetes.io/arch`, `kubernetes.io/os`, `topology.kubernetes.io/region|zone`, `node.kubernetes.io/instance-type`.

---

[← Previous: 6.1 Placement controls: overview](../06_scheduling/01_placement_controls_overview.md) | [Index](../README.md) | [Next: 6.3 Pod affinity / anti-affinity →](../06_scheduling/03_pod_affinity_anti_affinity.md)
