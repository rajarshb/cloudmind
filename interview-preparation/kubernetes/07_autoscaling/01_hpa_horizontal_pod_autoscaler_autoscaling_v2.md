[← Back to index](../README.md)

# 7.1 HPA (Horizontal Pod Autoscaler), `autoscaling/v2`

<p align="center">
  <img src="../assets/hpa_and_node_scaling.svg" alt="Animated autoscaling: HPA adds pods, node autoscaler adds a node" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Autoscaling: HPA adds Pods, a node autoscaler adds a node</sub></p>


## Understanding the HPA (plain English)

**What it does:** every 15 seconds the Horizontal Pod Autoscaler looks at a metric (e.g., average CPU use across Pods) and adjusts the Deployment's `replicas` to keep that metric near your target.

**The formula, with an example:**
`desiredReplicas = ceil( currentReplicas × currentMetric / targetMetric )`
- You target **60% CPU**, you have **4 Pods**, and current average is **90%**: `ceil(4 × 90/60) = ceil(6) = 6` → scale to 6.
- Load drops to 30%: `ceil(6 × 30/60) = 3` → scale down (but only after the stabilization window).
A ±10% **tolerance** prevents reacting to tiny differences.

**"Utilization" is relative to the *request*.** 90% CPU utilization means 90% of the Pod's CPU **request**. So **no CPU request → HPA cannot compute CPU utilization.**

**Where do metrics come from?** CPU/memory come from **metrics-server** (a small component that must be installed). Custom metrics (requests per second, queue length) come from an adapter (Prometheus Adapter) or KEDA.

**Scale-up vs scale-down behavior:** scale-up is fast by default; scale-down waits (default stabilization window **300 s**, using the highest recent recommendation) to avoid flapping. You can customize with `behavior` policies (e.g., "remove at most 10% per minute").

**Watch out:** (1) if your Git/GitOps manifest sets `replicas`, it will fight the HPA, so omit `replicas` when an HPA owns it; (2) HPA can't react faster than your app starts up; slow startup means slow scale-up; (3) the HPA only creates Pods: if the cluster has no room, Pods are Pending until nodes are added.


**Diagram: HPA control loop**

```mermaid
sequenceDiagram
  participant H as HPA controller every 15s
  participant M as metrics API
  participant D as Deployment scale subresource
  H->>M: get current metric for pods
  M-->>H: value
  H->>H: desired = ceil of current replicas times current over target, tolerance 10 percent
  H->>H: apply behavior policies and stabilization window, scale down default 300s
  H->>D: patch scale replicas
```

Control loop every **15 s** (`--horizontal-pod-autoscaler-sync-period`).

**Formula:** `desiredReplicas = ceil( currentReplicas × currentMetricValue / desiredMetricValue )`
Tolerance **±10 %** (no action if ratio within 0.9-1.1). Multiple metrics → takes the **max** result. Uses **requests** as denominator for Resource utilization (`averageUtilization` = usage / request) → **no CPU request, no CPU-utilization HPA**. Missing/unready pods handled conservatively (unready pods assumed 0% on scale-up, 100% on scale-down).

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata: {name: web}
spec:
  scaleTargetRef: {apiVersion: apps/v1, kind: Deployment, name: web}
  minReplicas: 3
  maxReplicas: 50
  metrics:
  - type: Resource
    resource: {name: cpu, target: {type: Utilization, averageUtilization: 65}}
  - type: Pods                                   # custom per-pod metric (via prometheus-adapter)
    pods: {metric: {name: http_requests_per_second}, target: {type: AverageValue, averageValue: "100"}}
  - type: External                               # e.g. SQS queue length
    external: {metric: {name: queue_depth, selector: {matchLabels: {queue: jobs}}}, target: {type: AverageValue, averageValue: "30"}}
  behavior:
    scaleUp:
      stabilizationWindowSeconds: 0
      policies:
      - {type: Percent, value: 100, periodSeconds: 60}
      - {type: Pods,    value: 4,   periodSeconds: 60}
      selectPolicy: Max
    scaleDown:
      stabilizationWindowSeconds: 300            # default 300s: uses the HIGHEST recommendation in window → prevents flapping
      policies: [{type: Percent, value: 10, periodSeconds: 60}]
```
Metrics pipeline:
```
 kubelet/cAdvisor ─► metrics-server ─► metrics.k8s.io API ─► HPA (CPU/memory)
 App ─► Prometheus ─► prometheus-adapter / KEDA ─► custom.metrics.k8s.io / external.metrics.k8s.io ─► HPA
```
Gotchas: Don't run HPA (CPU/mem) and VPA (Auto) on the same metric. HPA on a Deployment with `replicas:` set in Git → Argo/Flux **fights** HPA: **omit `replicas`** from manifest when HPA owns it. Slow-starting apps → scale-up lag: tune startup, use `minReadySeconds`, readiness, headroom. `ContainerResource` metric type scales on a single container (ignores sidecar noise). HPA can scale to **zero**? Not natively with Resource metrics (`minReplicas ≥ 1`, HPAScaleToZero alpha); **KEDA** can.

---

[← Previous: Part 7 Overview](../07_autoscaling/00_overview.md) | [Index](../README.md) | [Next: 7.2 VPA (Vertical Pod Autoscaler) →](../07_autoscaling/02_vpa_vertical_pod_autoscaler.md)
