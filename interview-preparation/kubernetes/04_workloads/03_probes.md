[← Back to index](../README.md)

# 4.3 Probes

<p align="center">
  <img src="../assets/probes_timeline.svg" alt="Startup, readiness and liveness probes on a timeline" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Startup, readiness and liveness probes on a timeline</sub></p>


## Understanding probes (plain English)

**The problem:** "Container is running" does not mean "the app works." A web server might be deadlocked, still loading data, or temporarily overloaded. Kubernetes cannot know unless you tell it *how to ask the app whether it is healthy*. That "question" is a **probe**: the kubelet periodically runs an HTTP request, TCP connection, command, or gRPC call and acts on the result.

> **Analogy: three doctor checks for a new employee.** *Startup probe:* "Have you finished waking up and settling in?" (don't judge them while still booting). *Readiness probe:* "Are you ready to take customers right now?" (if not, send customers elsewhere, but don't fire them). *Liveness probe:* "Are you alive and functioning, or stuck?" (if not, replace them.)

| Probe | If it fails | Use it for |
|---|---|---|
| **Startup** | Container is restarted | Slow-starting apps. Until it succeeds, the other two probes are paused, so a slow boot isn't mistaken for a failure |
| **Readiness** | Pod is **removed from Service endpoints** (no restart) | Not yet warmed up; temporarily overloaded; dependency unavailable |
| **Liveness** | Container is **killed and restarted** | Deadlocks and unrecoverable states |

**Tuning knobs:** `periodSeconds` (how often), `timeoutSeconds` (how long to wait for an answer), `failureThreshold` (how many consecutive failures before acting), `initialDelaySeconds`, `successThreshold`.

**Common mistakes (and why they cause outages):**
- *Liveness that checks the database.* If the database blips, every Pod is declared dead and restarted at once: a self-inflicted outage. Liveness should check only "is *this process* healthy."
- *Same endpoint for liveness and readiness.*
- *Too aggressive thresholds.* Under heavy load or CPU throttling the probe times out, Kubernetes restarts the Pod, load shifts to the remaining Pods, they time out too: a **restart storm**.
- *No readiness probe.* A starting Pod receives traffic before it can handle it.


**Diagram: Probe decision flow**

```mermaid
flowchart TD
  S["Container starts"] --> SP{"startupProbe passes?"}
  SP -->|"no, failureThreshold exceeded"| KR["Kill and restart container"]
  SP -->|"yes"| LP["liveness and readiness probes begin"]
  LP --> L{"Liveness OK?"}
  L -->|"no"| KR
  LP --> R{"Readiness OK?"}
  R -->|"yes"| IN["In Service endpoints: receives traffic"]
  R -->|"no"| OUT["Removed from endpoints: no restart"]
```

| Probe | Failure action | Purpose | Notes |
|---|---|---|---|
| **startup** | Kill & restart container | Protect slow-starting apps; disables liveness/readiness until success | Use instead of huge `initialDelaySeconds` |
| **liveness** | Kill & restart container | Detect deadlocks / unrecoverable state | **Never check dependencies (DB) in liveness** → cascading restarts |
| **readiness** | Remove from Service endpoints (no restart) | Is it able to serve *now*? | Can check dependencies carefully; beware global outage when shared dep fails |

Mechanisms: `httpGet`, `tcpSocket`, `exec`, `grpc` (native). Tunables: `initialDelaySeconds`, `periodSeconds`, `timeoutSeconds`, `successThreshold`, `failureThreshold`, `terminationGracePeriodSeconds` (probe-level).
Anti-patterns: identical liveness and readiness endpoints; liveness too aggressive under load (CPU throttling makes probe time out → restart storm); probes that call downstream services.

---

[← Previous: 4.2 Pod lifecycle & phases](../04_workloads/02_pod_lifecycle_and_phases.md) | [Index](../README.md) | [Next: 4.4 Init containers, sidecars, ephemeral containers →](../04_workloads/04_init_containers_sidecars_ephemeral_containers.md)
