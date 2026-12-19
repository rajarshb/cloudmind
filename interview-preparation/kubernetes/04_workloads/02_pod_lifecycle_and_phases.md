[← Back to index](../README.md)

# 4.2 Pod lifecycle & phases

## Understanding the Pod lifecycle (plain English)

A Pod has a **phase** (a coarse summary) and each container has a **state** (precise).

**Pod phases:**
| Phase | Means |
|---|---|
| `Pending` | Accepted, but not running yet: waiting to be scheduled, pulling images, or waiting for init containers |
| `Running` | At least one container is running (or starting/restarting) |
| `Succeeded` | All containers exited successfully and won't restart (typical for Jobs) |
| `Failed` | Containers ended and at least one failed |
| `Unknown` | The node can't be reached, so the state is unknown |

**Container states:** `Waiting` (something must finish before start: pulling image, back-off), `Running`, `Terminated` (finished; shows an exit code and reason).

**The statuses you see in `kubectl get pods`** (like `CrashLoopBackOff`, `ImagePullBackOff`) are friendly labels computed from these states.

**What is CrashLoopBackOff?** It is *not* an error cause; it is a *pattern*: the container keeps crashing and Kubernetes keeps restarting it, waiting longer each time (10s, 20s, 40s ... up to 5 minutes) to avoid hammering the node. The real reason is in `kubectl logs --previous` and in `describe` (exit code and reason).

**`restartPolicy`** decides whether the kubelet restarts a container that exited: `Always` (web services), `OnFailure` / `Never` (batch tasks).


**Diagram: Pod phases**

```mermaid
stateDiagram-v2
  [*] --> Pending
  Pending --> Running: scheduled, images pulled, containers started
  Running --> Succeeded: all containers exit 0 and restartPolicy is not Always
  Running --> Failed: non-zero exit without restart, or evicted
  Pending --> Failed: eviction or unrecoverable error
  Running --> Unknown: node unreachable
  Unknown --> Running: node recovers
  Succeeded --> [*]
  Failed --> [*]
```

**Diagram: Container states and CrashLoopBackOff**

```mermaid
stateDiagram-v2
  [*] --> Waiting
  Waiting --> Running: start ok
  Waiting --> Waiting: ImagePullBackOff or CreateContainerConfigError
  Running --> Terminated: process exits
  Terminated --> Waiting: restart with backoff 10s 20s 40s up to 5m
  Terminated --> [*]: restartPolicy Never or OnFailure with exit 0
```

```
 Pending ──► Running ──► Succeeded   (all containers exited 0, restartPolicy != Always)
    │           │   └──► Failed      (a container exited non-zero and won't restart / node died / evicted)
    │           └─ Unknown (node unreachable)
    └─ reasons: unscheduled, pulling images, waiting init containers

 Container states: Waiting (ContainerCreating, ImagePullBackOff, CrashLoopBackOff,
                    CreateContainerConfigError) / Running / Terminated (exitCode, reason)
 Pod conditions: PodScheduled → Initialized → ContainersReady → Ready
 "Ready" gates inclusion in Service endpoints.
```
- **CrashLoopBackOff** is a *state*, not a cause: kubelet restarts with exponential back-off (10s, 20s, 40s ... capped at **5 min**, reset after 10 min of success). Investigate with `logs --previous` and `describe` (exit code, reason).
- Exit codes: `0` ok, `1` generic app error, `126` not executable, `127` command not found, `137` SIGKILL (OOMKilled or killed after grace period), `139` SIGSEGV, `143` SIGTERM.

## Graceful termination: the exact sequence (frequent interview question)

<p align="center">
  <img src="../assets/graceful_shutdown.svg" alt="Timeline: endpoint removal races SIGTERM; preStop sleep fixes it" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Graceful shutdown: why you need a preStop sleep</sub></p>


**Diagram: The grace period as a timeline (illustrative)**

```mermaid
gantt
    title What happens in the 30 s grace period
    dateFormat X
    axisFormat %S
    section Service side
    Endpoint removal propagates         :crit, a1, 0, 8
    section Kubelet side
    preStop sleep 10                    :a2, 0, 10
    SIGTERM then app drains requests    :a3, 10, 20
    SIGKILL if still running            :crit, a4, 30, 1
```


## Understanding graceful shutdown (plain English)

**The situation:** a Pod must stop (rolling update, scale-down, node drain, you deleted it). We want in-progress requests to finish and no new ones to arrive.

> **Analogy: closing a restaurant.** You (1) put a "closed" sign on the door and stop seating new guests, (2) let diners finish their meals, (3) then lock up. If someone refuses to leave after a reasonable time, you escort them out.

**What Kubernetes does:**
1. Marks the Pod `Terminating`.
2. **At the same time** (in parallel!): (a) tells the Service system to remove this Pod from the list of endpoints so no *new* traffic is sent; (b) the kubelet runs the optional `preStop` hook, then sends **SIGTERM** to your app.
3. Your app should, on SIGTERM, stop accepting new connections, finish current requests, and exit.
4. If the app is still running after `terminationGracePeriodSeconds` (default 30 s), the kubelet sends **SIGKILL** (cannot be ignored).

**The classic bug (race condition):** step 2 happens in *parallel*, and removing a Pod from load balancers takes a few seconds to spread across all nodes and proxies. So your app may get SIGTERM and shut down *while some proxies still send it traffic*, causing connection errors (502/503) during every deployment.

**The fix:** add a `preStop` hook such as `sleep 10`. That delays SIGTERM long enough for everyone to stop sending traffic. Also make sure the grace period is longer than preStop + your drain time, and that your app really handles SIGTERM.


**Diagram: Graceful termination race**

```mermaid
sequenceDiagram
  participant U as User or controller
  participant API as apiserver
  participant EP as EndpointSlice controller
  participant KP as kube-proxy and LBs
  participant K as kubelet
  participant A as App PID 1
  U->>API: delete pod
  API->>API: set deletionTimestamp, pod is Terminating
  par endpoints path
    API->>EP: pod terminating
    EP->>KP: remove endpoint, takes seconds to propagate
  and kubelet path
    API->>K: watch event
    K->>A: preStop hook such as sleep 10
    K->>A: SIGTERM
  end
  A->>A: stop accepting, finish in-flight requests, exit
  Note over K,A: if still alive at terminationGracePeriodSeconds
  K->>A: SIGKILL exit code 137
```

```
 kubectl delete pod / rollout / drain / scale-down
        │
        ▼
 API sets deletionTimestamp; Pod → "Terminating"
        │
        ├────────────────────────────┬───────────────────────────────────────────┐
        ▼ (parallel! race!)          ▼                                           │
 EndpointSlice controller      kubelet: run preStop hook                         │
 removes pod from Service      then send SIGTERM to PID 1 of each container      │
 endpoints → kube-proxy/LBs    (grace period clock = terminationGracePeriodSeconds, │
 update (takes seconds!)        includes preStop time)                            │
        │                            │                                           │
        │                            ▼ app should: stop accepting, finish in-flight, exit
        │                            │
        └────────────────────────────┴──► if still running at deadline → SIGKILL (137)
 PROBLEM: SIGTERM can arrive BEFORE every kube-proxy / ingress / external LB has stopped sending traffic
          → connection errors during deploys.
 FIX: preStop `sleep 5-15` (or app keeps serving after SIGTERM for a few sec), then graceful drain;
      grace period > preStop + app drain time; readiness fails on SIGTERM.
```

---

[← Previous: 4.1 Pod: the atom of Kubernetes](../04_workloads/01_pod_the_atom_of_kubernetes.md) | [Index](../README.md) | [Next: 4.3 Probes →](../04_workloads/03_probes.md)
