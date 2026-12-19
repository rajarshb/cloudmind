[← Back to index](../README.md)

# 5.4 Resource model: requests, limits, allocatable

**Diagram: Where a node's CPU goes (illustrative 16-CPU node)**

```mermaid
sankey-beta

Node capacity 16 CPU,System and kube reserved,2
Node capacity 16 CPU,Allocatable,14
Allocatable,Requested by Pods,10
Allocatable,Free for scheduling,4
Requested by Pods,Actually used,6
Requested by Pods,Idle but reserved,4
```


## Understanding requests and limits (plain English)

**The two numbers you set per container, for CPU and memory:**
- **Request**: "I need *at least* this much." Kubernetes **reserves** it when choosing a node.
- **Limit**: "I must **never exceed** this." Enforced at runtime.

> **Analogy: a hotel.** The **request** is the room you *book*: the hotel guarantees it exists for you, so it can't be given to someone else. The **limit** is the maximum space you're allowed to take over; try to spread into the hallway and security stops you.

**How each number is used:**
| | Request | Limit |
|---|---|---|
| Scheduler | Uses it to decide if the Pod fits on a node (sum of requests on a node ≤ allocatable) | Ignored |
| Runtime (CPU) | Gives a *proportional share* when the CPU is busy | Throttles the container beyond it |
| Runtime (memory) | Used for eviction ranking | OOM kill beyond it |

**Units.** CPU: `1` = one core; `500m` = 500 millicores = half a core. Memory: `Mi`/`Gi` are binary (1 Mi = 1,048,576 bytes); `M`/`G` are decimal. **Beware:** `128m` for memory means 0.128 *bytes*: always use `Mi`/`Gi`.

**A scheduling example.** A node has 4 CPUs allocatable. Pod A requests 1.5, Pod B requests 2, so 3.5 are reserved. Pod C requesting 1 CPU **cannot** be placed there, even if A and B are idle and the node shows 5% real usage, because *the scheduler counts requests, not usage.*

**Why this is central to cost and reliability:**
- Requests too **high** → wasted money (nodes look full but are idle).
- Requests too **low** → Pods are packed too tightly and compete (slowness, evictions, OOM).
- No requests at all → Pod is **BestEffort**: first to be killed.
Right-sizing (using real usage data, VPA recommendations) is one of an SRE's biggest levers.

**Node allocatable.** A node's raw capacity is not all available to Pods: some is reserved for the operating system (`system-reserved`), the kubelet (`kube-reserved`), and an eviction buffer. What's left is **allocatable**.

**Other resources:** `ephemeral-storage` (local disk used by logs/emptyDir/writable layer), `hugepages`, and extended resources like GPUs (`nvidia.com/gpu`, requested as whole numbers).


**Diagram: From node capacity to allocatable**

```mermaid
flowchart TD
  CAP["Node capacity"] --> KR["minus kube-reserved"] --> SR["minus system-reserved"] --> EV["minus eviction threshold"] --> AL["Allocatable"]
  AL --> SCHED["Scheduler sums Pod REQUESTS against allocatable, not actual usage"]
```

```
 Node capacity (e.g. 16 CPU / 64 GiB)
   − kube-reserved         (kubelet, runtime)
   − system-reserved       (OS daemons)
   − eviction-threshold    (memory.available hard limit e.g. 100Mi)
   = ALLOCATABLE           ← scheduler sums pod REQUESTS against this
 kubectl describe node → "Allocatable", "Allocated resources"
```
Units: CPU `1` = 1 vCPU/core/hyperthread; `100m` = 0.1 CPU (millicores). Memory: `128Mi` (mebibyte, 2^20) vs `128M` (10^6): **a classic mistake**. `m` vs `M` in memory: `128m` means 0.128 bytes!

Other resources: `ephemeral-storage` (container writable layer + logs + emptyDir; exceeding limit → eviction), `hugepages-*`, extended resources (`nvidia.com/gpu`; requests == limits, integer only), pod `pids` limits.

**Pod-level resources**: set aggregate requests/limits for the whole Pod (alpha→beta→expected GA around 1.38 **[verify]**).
**In-place Pod resize**: change container CPU/memory without recreating the pod via `resize` subresource (beta in 1.33, progressed since **[verify GA status for your version]**).

## LimitRange & ResourceQuota

**In plain English:** they are two guard rails an administrator sets *per namespace*:
- **LimitRange** is about the **individual** Pod/container: it can *inject defaults* ("if you didn't specify a memory limit, you get 512Mi") and enforce min/max.
- **ResourceQuota** is about the **whole namespace** budget: total CPU, memory, number of Pods, Services, volumes, load balancers.
Once a quota covers CPU/memory, every new Pod **must** state requests/limits (or get them from a LimitRange); otherwise creation is rejected. That is a frequent cause of "forbidden: failed quota: must specify limits.cpu."

```yaml
apiVersion: v1
kind: LimitRange
metadata: {name: defaults, namespace: team-a}
spec:
  limits:
  - type: Container
    default:        {cpu: 500m, memory: 512Mi}   # default limits
    defaultRequest: {cpu: 100m, memory: 128Mi}   # default requests
    max: {memory: 4Gi}
---
apiVersion: v1
kind: ResourceQuota
metadata: {name: team-a-quota, namespace: team-a}
spec:
  hard:
    requests.cpu: "40"
    requests.memory: 160Gi
    limits.memory: 200Gi
    pods: "200"
    persistentvolumeclaims: "20"
    requests.storage: 2Ti
    services.loadbalancers: "2"
    count/deployments.apps: "50"
```
With a quota on cpu/memory, **every pod must specify** requests/limits (or LimitRange defaults) or creation is rejected (403 `must specify limits.cpu`).

---

[← Previous: 5.3 Downward API](../05_config_secrets_resources/03_downward_api.md) | [Index](../README.md) | [Next: 5.5 QoS classes & eviction order →](../05_config_secrets_resources/05_qos_classes_and_eviction_order.md)
