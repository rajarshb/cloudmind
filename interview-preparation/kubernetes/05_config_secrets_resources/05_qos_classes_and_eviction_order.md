[← Back to index](../README.md)

# 5.5 QoS classes & eviction order

<p align="center">
  <img src="../assets/qos_ladder.svg" alt="QoS classes and eviction order" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> QoS classes: who is evicted first when a node runs out of memory?</sub></p>


## Understanding QoS classes (plain English)

**The situation:** a node is running out of memory. Someone must go. Kubernetes decides *who* using a label it computes for every Pod: its **QoS (Quality of Service) class**, derived only from how you set requests and limits.

> **Analogy: an overbooked flight.** Passengers who paid for guaranteed premium seats are bumped last; flexible-ticket passengers next; standby passengers first.

| Class | How you get it | Treatment |
|---|---|---|
| **Guaranteed** | Every container sets CPU and memory requests **equal to** limits | Protected. Killed last |
| **Burstable** | Some requests/limits set, but not all equal | Middle. Ranked by how far usage exceeds the request |
| **BestEffort** | No requests or limits at all | Killed first |

**Four different ways a Pod can be removed (people mix these up):**
1. **OOM kill**: the **Linux kernel** kills a process that exceeded its own cgroup memory limit (exit 137). Immediate.
2. **Node-pressure eviction**: the **kubelet** proactively evicts Pods when the *node* is low on memory/disk/inodes/PIDs, before the kernel panics. Pod ends as `Failed/Evicted`.
3. **Preemption**: the **scheduler** removes lower-priority Pods to make room for a higher-priority Pending Pod.
4. **API-initiated eviction**: a drain or autoscaler asks politely via the Eviction API; **PodDisruptionBudgets are honored**.

**Practical rule:** give important services Guaranteed or well-sized Burstable resources, and never run production workloads as BestEffort.


**Diagram: QoS class decision**

```mermaid
flowchart TD
  S["Pod"] --> Q1{"Every container: CPU and memory requests equal limits?"}
  Q1 -->|"yes"| G["Guaranteed: evicted last"]
  Q1 -->|"no"| Q2{"Any request or limit set?"}
  Q2 -->|"yes"| B["Burstable: ranked by usage above request"]
  Q2 -->|"no"| BE["BestEffort: evicted first"]
```

**Diagram: OOM kill vs eviction vs preemption vs drain**

```mermaid
flowchart LR
  MP["Memory pressure"] --> LIM{"Container over its own memory limit?"}
  LIM -->|"yes"| OOM["Kernel OOM kill: exit 137, OOMKilled"]
  LIM -->|"no, node is low"| EVI["kubelet eviction by QoS and usage over request"]
  PEND["High priority pod unschedulable"] --> PRE["Scheduler preempts lower priority pods"]
  DR["Drain or autoscaler scale-down"] --> EAPI["Eviction API honors PDB"]
```

| Class | Condition | `oom_score_adj` | Evicted |
|---|---|---|---|
| **Guaranteed** | Every container has CPU+memory requests == limits | -997 | last |
| **Burstable** | At least one request/limit, not Guaranteed | 2..999 (computed: lower request ratio → higher score) | middle |
| **BestEffort** | No requests/limits at all | 1000 | first |

**Node-pressure eviction** (kubelet): thresholds (defaults, hard): `memory.available<100Mi`, `nodefs.available<10%`, `nodefs.inodesFree<5%`, `imagefs.available<15%` (Linux). Soft thresholds + grace periods optional. Within a QoS pass, kubelet ranks pods by (does usage exceed request?) → priority → usage over request. **Evicted pods** are left as `Failed` with reason `Evicted`: clean up with `kubectl delete pod --field-selector=status.phase=Failed`.
Distinguish: **eviction** (kubelet, graceful-ish, based on thresholds) vs **OOM kill** (kernel, immediate, cgroup or system memory exhaustion) vs **preemption** (scheduler removing lower-priority pods) vs **API-initiated eviction** (drain, PDB-aware).

---

[← Previous: 5.4 Resource model: requests, limits, allocatable](../05_config_secrets_resources/04_resource_model_requests_limits_allocatable.md) | [Index](../README.md) | [Next: Check yourself (Part 5) →](../05_config_secrets_resources/06_check_yourself_part_5.md)
