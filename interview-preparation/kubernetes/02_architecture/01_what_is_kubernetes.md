[← Back to index](../README.md)

# 2.1 What is Kubernetes?

**Diagram: Kubernetes at a glance (mind map)**

```mermaid
mindmap
  root((Kubernetes))
    Control plane
      API server
      etcd
      Scheduler
      Controller manager
    Nodes
      kubelet
      kube-proxy
      Container runtime
    Workloads
      Pod
      Deployment
      StatefulSet
      DaemonSet
      Job and CronJob
    Networking
      Service
      Ingress and Gateway
      DNS
      NetworkPolicy
      CNI
    Config and storage
      ConfigMap
      Secret
      PV and PVC
    Security
      RBAC
      Admission
      Pod Security
    Scaling
      HPA
      VPA
      Cluster Autoscaler
```


## Understanding Kubernetes (plain English)

**What it does, in one sentence:** you tell Kubernetes *what you want* ("run 3 copies of this container, keep them healthy, expose them on port 80"), and Kubernetes **continuously works to make reality match that description**, across a group of machines.

**The big features, each answering a pain from the story in §0.2:**
| Pain | Kubernetes feature |
|---|---|
| "Which server runs this?" | **Scheduling** (automatically places Pods) |
| "It crashed at 3 a.m." | **Self-healing** (restarts containers, replaces Pods, reschedules from dead nodes) |
| "Traffic doubled" | **Autoscaling** (more Pods, even more machines) |
| "Update with zero downtime" | **Rolling updates and rollbacks** |
| "How do I find service B?" | **Service discovery and load balancing** (stable names/addresses) |
| "Where do passwords/config go?" | **ConfigMaps and Secrets** |
| "Where does data live?" | **Persistent volumes** |

**Imperative vs declarative (the most important idea):**
- *Imperative*: "Do step 1, then step 2, then step 3." If a step fails halfway, you must figure out what to do next.
- *Declarative*: "Here is the end result I want." The system calculates the steps and **retries forever**.

> **Analogy: a thermostat.** You do not turn the heater on and off yourself; you set 22°C. The thermostat measures the room, compares it to 22°C, and acts. If someone opens a window, it reacts automatically. Kubernetes is a thermostat for your infrastructure.

Kubernetes (K8s) is an open-source **container orchestrator** and **declarative, level-triggered control-plane framework**. You declare **desired state** ("3 replicas of image X"); controllers continuously reconcile **actual state** toward it.

What it gives you: scheduling, self-healing, rolling updates/rollbacks, service discovery, load balancing, config/secret injection, storage orchestration, autoscaling, and an **extensible API** (CRDs + controllers = operators).

## The core idea: the reconciliation loop

<p align="center">
  <img src="../assets/reconcile_loop.svg" alt="Animated reconciliation loop: desired vs actual state, a pod crashes and is recreated" width="900">
</p>
<p align="center"><sub><b>Animated:</b> The reconciliation loop: how Kubernetes self-heals</sub></p>


**In plain English:** a *controller* is a small program running a never-ending loop:
1. **Look** at what you asked for (desired state).
2. **Look** at what actually exists (actual state).
3. **If they differ, do the smallest action** to move reality toward your request.
4. Go to step 1.

**Example:** You ask for 3 Pods. A Pod crashes, leaving 2. Next loop iteration the controller sees "want 3, have 2" and creates one more. You never wrote "restart crashed Pods"; it is just the natural consequence of the loop.

**Why "level-triggered" is a strength:** The controller reacts to **the current state** ("there are 2 Pods"), not to **events** ("a Pod died"). If the controller was offline and missed the event, it still sees "2 instead of 3" when it comes back and fixes it. Systems based on remembering every event are fragile; systems based on re-checking the state are robust.


**Diagram: Level-triggered reconcile loop**

```mermaid
flowchart LR
  D["Desired state in etcd"] --> DIFF{"Differs?"}
  O["Observe actual state"] --> DIFF
  DIFF -->|"yes"| ACT["Act: create / delete / update"]
  DIFF -->|"no"| WAIT["Wait for next event or resync"]
  ACT --> O
  WAIT --> O
```

```
        ┌───────────────────────────────────────────┐
        │                                           │
        ▼                                           │
  OBSERVE actual state ──► DIFF vs desired ──► ACT (create/delete/update)
        ▲                                           │
        └───────────────────────────────────────────┘
  Level-triggered: controller acts on "what IS the state now", not on "what event happened".
  So missing an event is OK; the next resync/reconcile fixes drift. (Robust > edge-triggered.)
```

---

[← Previous: Check yourself (Part 1)](../01_foundations/09_check_yourself_part_1.md) | [Index](../README.md) | [Next: 2.2 Cluster architecture →](../02_architecture/02_cluster_architecture.md)
