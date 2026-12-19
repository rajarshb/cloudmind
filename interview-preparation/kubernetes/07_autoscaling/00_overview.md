[← Back to index](../README.md)

# Part 7: Autoscaling

## Understanding autoscaling (plain English)

**The problem:** traffic is not constant. If you provision for peak, you waste money 90% of the time; if you provision for average, you fail at peak. **Autoscaling adjusts capacity automatically.**

There are **two directions** and **three layers**:
- **Horizontal scaling:** more *copies* (replicas). Cheap, resilient, the default for stateless apps.
- **Vertical scaling:** *bigger* copies (more CPU/memory per Pod). Limited, often needs restarts.

| Layer | Tool | What it changes | Triggered by |
|---|---|---|---|
| Pods (count) | **HPA**, **KEDA** | Number of replicas | CPU, memory, requests/s, queue length... |
| Pods (size) | **VPA** | CPU/memory requests of each Pod | Observed usage |
| Nodes (count) | **Cluster Autoscaler**, **Karpenter** | Number of machines | Pods that cannot be scheduled |

**How they cooperate:** traffic rises → HPA adds Pods → some don't fit → they go Pending → Karpenter/Cluster Autoscaler starts new nodes → Pods get scheduled. When traffic falls, the reverse happens (with deliberate delays to avoid flapping).


**Diagram: Three autoscaling layers working together**

```mermaid
flowchart TD
  LOAD["Traffic, queue depth, CPU"] --> HPA["HPA or KEDA: more replicas"]
  HPA --> PEND{"Pods unschedulable?"}
  PEND -->|"yes"| CA["Cluster Autoscaler or Karpenter: more nodes"]
  PEND -->|"no"| DONE["Pods run"]
  CA --> DONE
  VPA["VPA or in-place resize: bigger pods"] -.-> HPA
```


```
  Layer 1: Pod count      HPA / KEDA            (more replicas)
  Layer 2: Pod size       VPA / in-place resize (bigger pods)
  Layer 3: Node count     Cluster Autoscaler / Karpenter / cloud autopilot (more machines)
  Layer 4 (people):       capacity planning, headroom, quotas
```

---

[← Previous: 6.7 Other scheduling topics](../06_scheduling/07_other_scheduling_topics.md) | [Index](../README.md) | [Next: 7.1 HPA (Horizontal Pod Autoscaler), `autoscaling/v2` →](../07_autoscaling/01_hpa_horizontal_pod_autoscaler_autoscaling_v2.md)
