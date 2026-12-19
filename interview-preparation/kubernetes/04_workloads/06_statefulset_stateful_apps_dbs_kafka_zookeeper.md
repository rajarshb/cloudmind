[← Back to index](../README.md)

# 4.6 StatefulSet (stateful apps: DBs, Kafka, ZooKeeper, etcd)

## Understanding StatefulSets (plain English)

**Stateless vs stateful.** A *stateless* app keeps nothing important locally: any replica can answer any request, and any replica can be replaced by a fresh clone (web servers, APIs). A *stateful* app holds data or identity that matters: databases, message queues, clustered systems (Postgres, Kafka, Zookeeper, etcd).

> **Analogy: cattle vs pets.** Cattle are interchangeable; if one is lost, buy another. Pets have names and histories; each one is irreplaceable. Deployments manage cattle. **StatefulSets manage pets.**

**What a StatefulSet guarantees (that a Deployment does not):**
1. **Stable names:** Pods are called `db-0`, `db-1`, `db-2`. If `db-1` dies, the replacement is again named `db-1`.
2. **Stable storage:** each Pod gets its **own** PersistentVolumeClaim (`data-db-0`, ...). When `db-1` is rescheduled, it re-attaches to **its own** disk.
3. **Ordered operations:** created in order 0, 1, 2; terminated in reverse; updated in reverse. So a primary/replica database can start the primary first.
4. **Stable network identity:** each Pod gets a predictable DNS name through a **headless Service**.

**What is a headless Service?** A normal Service has one virtual IP that load-balances. A *headless* Service (`clusterIP: None`) has **no** virtual IP; DNS instead returns the **individual Pod addresses**, so a Pod can reach a *specific* peer: `db-0.db.prod.svc.cluster.local`. Clusters need that (e.g., "replica 2, connect to the primary at db-0").

**Watch out:**
- Deleting a StatefulSet does **not** delete its disks by default (a safety feature). Check `persistentVolumeClaimRetentionPolicy`.
- If a node dies, Kubernetes will **not** immediately recreate a StatefulSet Pod elsewhere, because it cannot be sure the old one is really dead and two Pods writing to the same data would be catastrophic ("at most one" guarantee).
- `partition` in the update strategy lets you roll an update to only the highest-numbered Pods first (a built-in canary).
- Running a production database yourself in Kubernetes requires care; prefer an **operator** or a managed database service.


**Diagram: StatefulSet identity and storage**

```mermaid
flowchart LR
  subgraph STS["StatefulSet db: created in order 0, 1, 2 and updated in reverse"]
    P0["db-0"] --> PVC0[("PVC data-db-0")]
    P1["db-1"] --> PVC1[("PVC data-db-1")]
    P2["db-2"] --> PVC2[("PVC data-db-2")]
  end
  HS["Headless Service db, clusterIP None"] -.->|"DNS db-0.db"| P0
  HS -.-> P1
  HS -.-> P2
```

Guarantees: **stable network identity** (`web-0`, `web-1`...), **stable per-pod storage** (PVC per replica via `volumeClaimTemplates`), **ordered, graceful** deploy/scale/update (`podManagementPolicy: OrderedReady` default; `Parallel` available).

```yaml
apiVersion: v1
kind: Service
metadata: {name: db}
spec:
  clusterIP: None                 # HEADLESS: DNS returns pod IPs, per-pod DNS names
  selector: {app: db}
  ports: [{port: 5432}]
---
apiVersion: apps/v1
kind: StatefulSet
metadata: {name: db}
spec:
  serviceName: db                 # governing headless service (required)
  replicas: 3
  selector: {matchLabels: {app: db}}
  updateStrategy:
    type: RollingUpdate
    rollingUpdate: {partition: 2} # only ordinals >= 2 get updated → staged/canary rollout
  persistentVolumeClaimRetentionPolicy:
    whenDeleted: Retain           # Retain | Delete   (GA)
    whenScaled: Retain
  template:
    metadata: {labels: {app: db}}
    spec:
      containers:
      - name: pg
        image: postgres:16
        volumeMounts: [{name: data, mountPath: /var/lib/postgresql/data}]
  volumeClaimTemplates:
  - metadata: {name: data}
    spec:
      accessModes: ["ReadWriteOnce"]
      storageClassName: fast-ssd
      resources: {requests: {storage: 100Gi}}
```
DNS: `db-0.db.<ns>.svc.cluster.local`. Update order is **reverse ordinal** (N-1 → 0). Scaling down keeps PVCs by default (data-safety). A StatefulSet pod on a failed node is **not** auto-rescheduled until the node is confirmed gone (at-most-one semantic) → manual force delete or node-shutdown handling (**non-graceful node shutdown** feature, GA).
StatefulSet ≠ "run a database in prod easily": prefer **operators** (CloudNativePG, Strimzi, etc.) or managed services.

---

[← Previous: 4.5 ReplicaSet → Deployment](../04_workloads/05_replicaset_deployment.md) | [Index](../README.md) | [Next: 4.7 DaemonSet (one pod per (matching) node) →](../04_workloads/07_daemonset_one_pod_per_matching_node.md)
