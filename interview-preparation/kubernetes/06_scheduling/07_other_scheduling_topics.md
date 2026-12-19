[← Back to index](../README.md)

# 6.7 Other scheduling topics

**Brief explanations:** *Scheduling gates* hold a Pod back until some external system (a quota/queue manager) allows it. *Descheduler* evicts Pods so they can be rescheduled better. *Kueue/Volcano* are job-queueing and batch/gang schedulers (all-or-nothing placement for ML jobs). *WaitForFirstConsumer* delays creating a disk until the Pod's node/zone is known, so the disk is created in the right zone. *DRA* lets Pods ask for specialized hardware (GPUs) with richer requirements than a simple count.

- **Scheduling gates** (`schedulingGates`): hold pod from being scheduled until external controller (quota/queueing, e.g. Kueue) removes the gate.
- **Pod overhead** (RuntimeClass), **nodeName** (bypasses scheduler), **custom schedulers** (Volcano, YuniKorn for batch/gang scheduling), **Kueue** (job queueing), **DRA** (GPU/accelerator claims), **Descheduler** (evict to rebalance).
- **Volume topology**: `volumeBindingMode: WaitForFirstConsumer` delays PV provisioning until pod scheduled, so the zonal disk lands in the right zone. With `Immediate` → pod can become unschedulable ("volume node affinity conflict").
- **Node-local things**: hostPort limits scheduling (port conflicts).

## Scheduling debug flow

**Diagram: Pending pod debugging tree**

```mermaid
flowchart TD
  P["Pod Pending"] --> E["kubectl describe pod: FailedScheduling event"]
  E --> I["Insufficient cpu or memory"] --> I2["Right-size requests or add nodes"]
  E --> T["untolerated taint"] --> T2["Add toleration or use the right pool"]
  E --> A["node affinity or selector mismatch"] --> A2["Fix labels"]
  E --> S["anti-affinity or topology spread"] --> S2["Relax rule or add capacity per domain"]
  E --> V["volume node affinity conflict or unbound PVC"] --> V2["StorageClass, zone, WaitForFirstConsumer"]
  E --> M["Too many pods"] --> M2["kubelet maxPods or CNI IP limits"]
  E --> N["No events"] --> N2["Scheduler down, wrong schedulerName, scheduling gate"]
```

```
 Pod Pending?
   kubectl describe pod → Events "FailedScheduling" message tells exactly which filter failed:
   ├─ Insufficient cpu/memory      → requests too high or cluster full → right-size, add nodes (autoscaler)
   ├─ untolerated taint            → add toleration / pick pool
   ├─ didn't match node affinity   → labels/selector mismatch
   ├─ didn't match pod anti-affinity / topology spread → relax or add capacity in domain
   ├─ volume node affinity conflict / unbound PVC → storage class, zone, WaitForFirstConsumer
   ├─ Too many pods                → node `maxPods` (kubelet --max-pods, CNI IP limits e.g. AWS ENI)
   └─ no events at all             → scheduler down / wrong schedulerName / scheduling gate
```

---

[← Previous: 6.6 PriorityClass & preemption](../06_scheduling/06_priorityclass_and_preemption.md) | [Index](../README.md) | [Next: Part 7 Overview →](../07_autoscaling/00_overview.md)
