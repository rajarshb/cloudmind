[← Back to index](../README.md)

# 4.10 Other core objects

**Plain-English explanations of the supporting objects:**
- **Namespace:** a virtual folder to separate teams/apps/environments.
- **ResourceQuota:** a *budget* for a namespace: "team-a may use at most 40 CPUs, 160 GiB memory, 200 Pods in total." Prevents one team from consuming the cluster.
- **LimitRange:** per-Pod/container *defaults and bounds* inside a namespace: "if you forget to set limits, you get these; no container may exceed 4 GiB."
- **PodDisruptionBudget (PDB):** "during **voluntary** disruptions (node drains, upgrades), keep at least N Pods of this app available." It protects you from yourself: without it, a node upgrade could take down all replicas at once. *It does not protect against crashes.* **Classic trap:** if the PDB demands as many Pods as exist (`minAvailable` = replicas), nodes can **never** be drained and upgrades hang.
- **PriorityClass:** numeric importance; higher-priority Pods are scheduled first and may preempt lower ones.
- **RuntimeClass:** choose a different container runtime for a Pod (e.g., a sandboxed one for untrusted code).
- **Lease:** a tiny lock/heartbeat object used for node health and leader election.
- **Event:** a short notice "scheduled," "pulled image," "probe failed." Visible in `describe`; kept only about an hour by default.


**Diagram: PodDisruptionBudget and drain**

```mermaid
sequenceDiagram
  participant A as Admin
  participant API as apiserver eviction API
  participant PDB as PDB check
  participant P as Pod
  A->>API: kubectl drain node, cordon then evict pods
  API->>PDB: eviction request for pod
  alt budget allows
    PDB-->>API: allowed
    API->>P: graceful termination
  else would violate budget
    PDB-->>API: 429 retry later
    Note over A: drain hangs forever if minAvailable equals replicas
  end
```

- **Namespace**, **ResourceQuota** (aggregate caps), **LimitRange** (per-pod/container defaults/min/max), **PodDisruptionBudget**, **PriorityClass**, **RuntimeClass**, **Lease**, **Event**, **EndpointSlice**, **HorizontalPodAutoscaler**, **CustomResourceDefinition**.

```yaml
# PodDisruptionBudget: limits VOLUNTARY disruptions (drain, upgrades, autoscaler evictions)
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata: {name: web-pdb}
spec:
  minAvailable: 2           # or maxUnavailable: 1 (not both)
  selector: {matchLabels: {app: web}}
  unhealthyPodEvictionPolicy: AlwaysAllow   # lets drain evict not-Ready pods; avoids stuck drains
```
**PDB gotchas**: `minAvailable == replicas` (or `maxUnavailable: 0`) → node drains **hang forever** (a top upgrade-outage cause). PDBs do **not** protect against involuntary disruptions (node crash, OOM). `kubectl delete pod` bypasses PDB; the **Eviction API** honors it.

---

[← Previous: 4.9 Services & Endpoints (preview; internals in Part 8)](../04_workloads/09_services_and_endpoints_preview_internals_in.md) | [Index](../README.md) | [Next: Check yourself (Parts 3-4) →](../04_workloads/11_check_yourself_parts_3_4.md)
