[← Back to index](../README.md)

# 4.5 ReplicaSet → Deployment

## Understanding ReplicaSets and Deployments (plain English)

**Problem:** a bare Pod is mortal. If it dies or its node dies, nothing brings it back. Also, you usually want *several identical copies* for capacity and availability.

**ReplicaSet:** "keep N identical Pods running." It uses a label selector to count its Pods and creates or deletes Pods to match N. You almost never create one yourself.

**Deployment:** sits *on top of* ReplicaSets and adds **updates and rollbacks**. When you change the Pod template (e.g., a new image), the Deployment creates a **new ReplicaSet** and gradually moves Pods from the old one to the new one. The old ReplicaSet is kept (scaled to zero) so you can instantly roll back.

> **Analogy: a shop manager and shifts.** The Deployment is the manager who says "I need 4 cashiers at all times." Each ReplicaSet is a *roster* (shift) of cashiers. When a new uniform policy (new version) starts, the manager brings in cashiers from the new roster one at a time, sending an old one home only after a new one is ready, so the shop never lacks staff.

**Parent-child chain:** Deployment → ReplicaSet → Pods. `kubectl get deploy,rs,pods` shows all three. The weird name suffixes (`web-6d5f7c9b8d-x2k4p`) are: ReplicaSet hash + random Pod suffix.

Stateless apps (web servers, APIs) should use a Deployment. For databases and other stateful systems, see StatefulSet (§4.6).


## ReplicaSet
Keeps N identical pods running via label selector. You almost never create one directly.

## Deployment (stateless apps)

<p align="center">
  <img src="../assets/rolling_update.svg" alt="Animated rolling update with maxSurge 1 and maxUnavailable 0" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Rolling update with zero downtime</sub></p>


## Understanding rolling updates with real numbers

**Two dials control how fast and how safely an update proceeds:**
- `maxSurge`: how many **extra** Pods may exist above the desired count during the update.
- `maxUnavailable`: how many Pods may be **missing** (not ready) during the update.
Defaults are 25% each (rounded up for surge, down for unavailable).

**Example:** `replicas: 4`, `maxSurge: 1`, `maxUnavailable: 0` ("never reduce capacity").
1. Start: 4 old Pods running.
2. Create 1 new Pod (now 5 total: allowed because of surge 1). Wait until it is **Ready**.
3. Terminate 1 old Pod (back to 4 total: 3 old + 1 new). Capacity never dropped below 4.
4. Repeat until all 4 are new.
With `maxUnavailable: 1, maxSurge: 0`, Kubernetes would first remove an old Pod, then add a new one: no extra resources needed, but capacity dips to 3 during each step.

**Other important fields:**
- `minReadySeconds`: a new Pod must stay Ready this long before it counts, catching Pods that start OK and crash soon after.
- `progressDeadlineSeconds` (default 600): if the rollout makes no progress in this time, Kubernetes marks it **failed**, but **does not roll back automatically**. Your pipeline or tool must do that.
- `revisionHistoryLimit` (default 10): how many old ReplicaSets to keep for rollback.
- `selector`: must match the template's labels and **cannot be changed later**.
- `strategy: Recreate`: kill everything, then start the new version (causes downtime; only for apps that cannot run two versions at once).

**What triggers a rollout?** Only a change to `spec.template` (image, env, resources, ...). Changing `replicas` just scales.

**Why a rollout can get stuck:** new Pods not becoming Ready (bad image, failing readiness probe, missing config), insufficient cluster resources, quota limits, or a PodDisruptionBudget. Debug with `kubectl rollout status`, `kubectl describe` on the new ReplicaSet/Pods.


**Diagram: Rolling update algorithm**

```mermaid
flowchart TD
  A["spec.template changed"] --> B["Create new ReplicaSet"]
  B --> C["Scale new RS up by maxSurge"]
  C --> D{"New pods Ready for minReadySeconds?"}
  D -->|"yes"| E["Scale old RS down within maxUnavailable budget"]
  D -->|"not within progressDeadlineSeconds"| F["Condition ProgressDeadlineExceeded: no automatic rollback"]
  E --> G{"Old RS at 0?"}
  G -->|"no"| C
  G -->|"yes"| H["Rollout complete: old RS kept for rollback"]
```

Manages ReplicaSets; each pod-template change → **new ReplicaSet** (hash in name: `web-6d5f7c9b8d`). Old RSs kept (`revisionHistoryLimit`, default **10**) for rollback.

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: {name: web}
spec:
  replicas: 4
  revisionHistoryLimit: 5
  progressDeadlineSeconds: 600         # rollout marked Failed (condition) after this; K8s does NOT auto-rollback
  minReadySeconds: 10                  # pod must be Ready this long to count as available
  selector:
    matchLabels: {app: web}            # IMMUTABLE after creation; must match template labels
  strategy:
    type: RollingUpdate                # or Recreate (kill all, then start)
    rollingUpdate:
      maxSurge: 25%                    # extra pods above desired (default 25%, rounded up)
      maxUnavailable: 25%              # pods that may be unavailable (default 25%, rounded down)
  template:                            # POD TEMPLATE: same as Pod spec
    metadata: {labels: {app: web}}
    spec:
      containers:
      - name: app
        image: myrepo/web:1.4.2
```

**Rolling update flow** (replicas=4, maxSurge=1, maxUnavailable=0):
```
 RS-old: 4 ■■■■           RS-new: 0
 step1:  4 ■■■■  (surge)  RS-new: 1 □ (starting)
 step2:  3 ■■■   (after new Ready) RS-new: 1 ■ → then new:2 starting...
 ...
 end:    0                RS-new: 4 ■■■■
 Availability preserved because old pods only removed after new ones are Ready.
```
- Triggers rollout: changes to `spec.template` only (not `replicas`).
- `kubectl rollout undo` restores previous template (new revision number).
- **Does not auto-rollback**. Use Argo Rollouts/Flagger for progressive delivery (canary, blue/green with metric analysis).
- Rollout stuck? → `kubectl rollout status`, `describe rs`, check readiness, quota, image pull, PDB, unschedulable.

## Deployment strategies beyond built-in

**Diagram: Canary release with automatic rollback**

```mermaid
stateDiagram-v2
  [*] --> Canary5: deploy v2 to 5 percent of traffic
  Canary5 --> Check1: watch error rate and latency
  Check1 --> Canary25: metrics healthy
  Canary25 --> Check2: bake time
  Check2 --> Full: metrics healthy
  Check1 --> Rollback: SLO breached
  Check2 --> Rollback: SLO breached
  Rollback --> [*]: back to v1
  Full --> [*]: v2 serves 100 percent
```


**In plain English:**
- **Blue/green:** run the new version (green) **fully alongside** the old (blue). When green passes tests, flip the traffic switch all at once. Rollback = flip back. Cost: double resources during the switch.
- **Canary:** send a **small slice** of real traffic (say 5%) to the new version, watch error rates and latency, then increase gradually. Named after the canary in the coal mine: a small early warning.
- **Shadow (mirroring):** copy real traffic to the new version but ignore its responses, to test under real load without risk.
- **Feature flags:** deploy the code switched **off**, then turn the feature on for chosen users. Separates "deploying" from "releasing."
Tools like Argo Rollouts and Flagger automate canaries and rollbacks based on metrics.

| Strategy | How |
|---|---|
| Blue/Green | Two Deployments; switch Service selector / Ingress / Gateway route |
| Canary | Small replica ratio or weighted routing (Gateway API / mesh / Ingress annotations / Argo Rollouts) |
| Shadow/mirroring | Mesh or Gateway API `RequestMirror` |
| Feature flags | App-level; decouple deploy from release |

---

[← Previous: 4.4 Init containers, sidecars, ephemeral containers](../04_workloads/04_init_containers_sidecars_ephemeral_containers.md) | [Index](../README.md) | [Next: 4.6 StatefulSet (stateful apps: DBs, Kafka, ZooKeeper, etcd) →](../04_workloads/06_statefulset_stateful_apps_dbs_kafka_zookeeper.md)
