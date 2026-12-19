[← Back to index](../README.md)

# 2.3 Control plane components in depth

## 2.3.1 etcd

<p align="center">
  <img src="../assets/raft_replication.svg" alt="Animated etcd write: leader, followers, majority commit" width="900">
</p>
<p align="center"><sub><b>Animated:</b> etcd write path: majority (quorum) before 'committed'</sub></p>


**In plain English:** etcd is the cluster's **database** and its single source of truth. It stores every object (Pods, Services, Secrets, ConfigMaps, ...) as key-value pairs: key `/registry/pods/default/web-1`, value = the Pod's data.

> **Analogy: the official ledger of a company.** If the ledger is lost, the company no longer knows who owns what. If two copies disagree, chaos. So the ledger must be *safe* and *consistent*.

**The problem it solves:** One database server is a single point of failure. A group of database servers can disagree ("split brain"). etcd solves both using a **consensus algorithm called Raft**.

**How Raft works, in simple terms:**
- There are several etcd members (usually 3 or 5). One is elected **leader**; the others are **followers**.
- Every write goes to the leader. The leader sends it to followers and waits until a **majority** confirm they've saved it to disk. Only then is the write "committed."
- If the leader dies, the followers hold an election and pick a new leader.
- **Majority (quorum)** = more than half. With 3 members, quorum is 2, so you can lose **1** member. With 5 members you can lose **2**. With 4 members quorum is 3, so you still tolerate only 1 failure, which is why **even numbers add cost without more safety**.

**Why disk speed is critical:** each committed write must be flushed to disk (`fsync`) on a majority of members. Slow disks = slow cluster. This is the #1 etcd performance issue.

**What happens if etcd is down?** The API server cannot read or write state, so you cannot create/change anything, controllers stall, and kubectl fails. **But Pods already running keep running** (kubelets continue what they were doing). That is a useful "static stability" property.

**Watch out:** etcd has a size quota (default 2 GiB). If full, it goes read-only: the cluster freezes for writes until you compact/defragment. This is a classic outage.


**Diagram: etcd Raft write path**

```mermaid
sequenceDiagram
  participant API as kube-apiserver
  participant L as etcd leader
  participant F1 as etcd follower 1
  participant F2 as etcd follower 2
  API->>L: Put key
  L->>L: append to WAL and fsync
  L->>F1: AppendEntries
  L->>F2: AppendEntries
  F1-->>L: ack after fsync
  Note over L: quorum reached, 2 of 3
  L-->>API: committed, new revision
  L->>F2: commit index
```

- Distributed, strongly-consistent key-value store using the **Raft** consensus algorithm. **All cluster state** lives here (Pods, Secrets, ConfigMaps, ...). Keys look like `/registry/pods/<ns>/<name>`.
- **Quorum** = ⌊n/2⌋+1. 3 members tolerate 1 failure; 5 tolerate 2. Even numbers add no fault tolerance (4 tolerates 1, same as 3 but with more write cost). Use 3 or 5, never more than 7.
- Writes go through the Raft **leader** and require majority fsync → **disk fsync latency is the #1 etcd performance factor**. Use dedicated SSD/NVMe. Metric: `etcd_disk_wal_fsync_duration_seconds` (p99 should be < 10 ms).
- Default DB size quota **2 GiB** (`--quota-backend-bytes`); recommended max ≈ **8 GiB**. On exceeding quota etcd raises a `NOSPACE` alarm and goes **read-only** → cluster becomes unable to change. Fix: compact + defrag + `etcdctl alarm disarm`.
- **MVCC**: every key has revisions. Needs **compaction** (API server does periodic compaction, default every 5 minutes) and **defragmentation** (manual) to reclaim disk.
- **Watch** is the backbone: all controllers watch via API server, which multiplexes watches from etcd (**watch cache** in the API server reduces etcd load).
- Backup: `etcdctl snapshot save`. Restore: `etcdctl snapshot restore` (creates new data dir; cluster identity reset).

```bash
ETCDCTL_API=3 etcdctl --endpoints=https://127.0.0.1:2379 \
  --cacert=/etc/kubernetes/pki/etcd/ca.crt \
  --cert=/etc/kubernetes/pki/etcd/server.crt \
  --key=/etc/kubernetes/pki/etcd/server.key \
  snapshot save /backup/etcd-$(date +%F).db
etcdctl endpoint status -w table ; etcdctl endpoint health ; etcdctl member list
```

## 2.3.2 kube-apiserver (the front door; the ONLY component that talks to etcd)

**In plain English:** the **API server** is the **front door and receptionist** of the cluster. It is a web server exposing a REST API. `kubectl`, the scheduler, kubelets, controllers, dashboards, and CI systems *all* talk to it, and **only it talks to etcd**.

**Why a single front door?** One place to enforce identity, permissions, rules, and auditing. Everything is consistent and logged.

**What happens to every request (in plain words):**
1. **Authentication, "who are you?"** Checks a certificate, token, or identity-provider login. Fails → `401`.
2. **Authorization, "are you allowed?"** Checks RBAC rules ("may this user create Pods in namespace dev?"). Fails → `403`.
3. **Mutating admission, "let me fix/adjust that."** Plug-ins may *modify* the object, e.g., add default values or inject a sidecar container.
4. **Schema validation, "is it well-formed?"** Is `replicas` a number? Are required fields present?
5. **Validating admission, "does it break any rule?"** Policies can *reject* it (e.g., "containers must not run as root," "namespace quota exceeded").
6. **Save to etcd.**
7. Respond, and notify anyone **watching** for changes.

> **Analogy: airport security.** Passport check (authN) → boarding pass check (authZ) → baggage handling that may repack your bag (mutating) → X-ray rejects prohibited items (validating) → you are recorded as boarded (etcd).

**Watching:** components do not keep asking "anything new?". They open a long-lived **watch** connection and get a push whenever something changes. This is efficient and is how controllers react within milliseconds.

**Optimistic concurrency (`resourceVersion`):** each object has a version number. If two people edit the same object, the second write (based on stale data) is rejected with `409 Conflict`, preventing silent overwrites.

**The API server is stateless**, so you can run several copies behind a load balancer for high availability.


**Diagram: API request lifecycle**

```mermaid
flowchart LR
  C["Client"] --> TLS["TLS"] --> AN["1 Authentication"] --> AZ["2 Authorization: Node, RBAC"] --> MA["3 Mutating admission"] --> SV["4 Schema validation"] --> VA["5 Validating admission"] --> ET[("6 Persist to etcd")] --> RS["7 Response and notify watchers"]
  AN -.->|"401"| X1["Reject"]
  AZ -.->|"403"| X2["Reject"]
  VA -.->|"4xx"| X3["Reject"]
```

Responsibilities: REST API (resources under `/api/v1` (core) and `/apis/<group>/<version>`), authentication, authorization, admission, validation, persistence, watch, aggregation layer, OpenAPI.

**Request lifecycle (every write):**
```
 client ──TLS──►  1. AUTHENTICATION   (who are you?)  x509 client certs, bearer/SA tokens (JWT),
                                      OIDC, webhook, (static tokens discouraged)
                  2. AUTHORIZATION    (may you?)       Node, RBAC, ABAC(legacy), Webhook
                  3. MUTATING ADMISSION   (can change the object)  e.g. inject sidecar, defaults,
                                      MutatingAdmissionWebhook, MutatingAdmissionPolicy (CEL)
                  4. SCHEMA VALIDATION    (object well-formed per OpenAPI)
                  5. VALIDATING ADMISSION (can only accept/reject) e.g. PodSecurity, ResourceQuota,
                                      ValidatingAdmissionWebhook, ValidatingAdmissionPolicy (CEL)
                  6. PERSIST to etcd  ──► 7. response + watchers notified
```
- Order matters: mutating before validating so validators see the final object.
- **Priority & Fairness (APF)**: protects API server from overload by classifying requests into priority levels/flow schemas (replaced the old max-inflight limits as the main mechanism). Returns HTTP **429** with `Retry-After`.
- **Aggregated API / CRDs**: extend the API (`metrics.k8s.io`, custom resources).
- Stateless → scale horizontally behind an LB (HA). Use `--etcd-servers`.
- **resourceVersion**: opaque version from etcd revision used for **optimistic concurrency** (update fails with 409 Conflict if stale) and for **watch** resumption (a too-old version → `410 Gone` → client must relist).
- **Server-Side Apply (SSA)**: field-level ownership tracking (`managedFields`) so multiple controllers/tools can own different fields; conflicts reported explicitly.

## 2.3.3 kube-scheduler

<p align="center">
  <img src="../assets/scheduler_funnel.svg" alt="Animated scheduler: filter nodes, score nodes, bind the pod" width="900">
</p>
<p align="center"><sub><b>Animated:</b> How the scheduler picks a node: FILTER then SCORE</sub></p>


**In plain English:** the scheduler decides **which node each new Pod runs on**. It does *not* start the Pod. It only writes "this Pod → node X" into the Pod's record. The kubelet on node X then does the work.

> **Analogy: a restaurant host seating guests.** The host knows which tables are free, how big each party is, and special requests (window seat, away from the kitchen). The host picks the best table for each party, but waiters serve them.

**How it decides, in two phases:**
1. **Filter (eliminate impossible nodes).** Rules that must be true: enough free CPU/memory *as promised via requests*; the node's taints are tolerated; labels match the Pod's nodeSelector/affinity; the needed storage is reachable; the port isn't already used, and so on. Nodes failing any rule are removed.
2. **Score (rank the possible nodes).** Each remaining node gets points for soft preferences: spreading Pods out, having the image already cached, preferred affinities, balanced resource use. The highest score wins (ties broken randomly).
If no node passes the filter, the Pod stays **Pending** and the reason appears in `kubectl describe pod` (e.g., "0/10 nodes are available: 3 Insufficient cpu...").

**Key idea: the scheduler uses *requests*, not actual usage.** A node whose real CPU use is 5% can still be "full" if the Pods on it have *requested* all of its CPU. This is why over-requesting wastes money and under-requesting causes overload.

**Preemption:** if a high-priority Pod cannot fit anywhere, the scheduler may evict lower-priority Pods to make room.


**Diagram: Scheduler pipeline**

```mermaid
flowchart TD
  Q["Pending pod in scheduling queue: activeQ, backoffQ, unschedulable"] --> PF["PreFilter"] --> F["Filter: drop infeasible nodes"]
  F --> ANY{"Any node fits?"}
  ANY -->|"no"| PRE["PostFilter: preemption"] --> RET["Requeue with nominatedNodeName"]
  ANY -->|"yes"| SC["Score 0-100 per node"] --> SEL["Pick highest score"] --> RES["Reserve and Permit"] --> BIND["Binding cycle: PreBind, Bind writes spec.nodeName, PostBind"]
```

Assigns **unscheduled Pods** (`spec.nodeName` empty) to nodes. Does **not** start pods; it **binds** (writes `nodeName`) and kubelet does the rest.

```
 Pod pending ──► SCHEDULING QUEUE (activeQ / backoffQ / unschedulablePods; priority-sorted)
                        │
          ┌─────────────▼───────────────────────────────────────────┐
          │ SCHEDULING CYCLE (serial, one pod at a time)            │
          │  1. PreFilter                                           │
          │  2. FILTER   (hard constraints: drop infeasible nodes)  │
          │      NodeResourcesFit, NodeAffinity, TaintToleration,   │
          │      PodAffinity, TopologySpread(DoNotSchedule),        │
          │      VolumeBinding, NodePorts, NodeName...              │
          │  3. (if none fit) PostFilter → PREEMPTION               │
          │  4. SCORE    (soft prefs: rank feasible nodes 0-100)    │
          │      LeastAllocated/MostAllocated, ImageLocality,       │
          │      InterPodAffinity, NodeAffinity(preferred), Spread  │
          │  5. NormalizeScore → pick highest (ties broken randomly)│
          │  6. Reserve → Permit                                    │
          └─────────────┬───────────────────────────────────────────┘
          ┌─────────────▼───────────────────────────────────────────┐
          │ BINDING CYCLE (async): PreBind (e.g. bind PVs) → Bind   │
          │  (POST pods/binding) → PostBind                         │
          └─────────────────────────────────────────────────────────┘
```
- Plugin-based **Scheduling Framework**; profiles in `KubeSchedulerConfiguration`. Multiple schedulers supported (`spec.schedulerName`).
- `percentageOfNodesToScore`: in large clusters scheduler scores only a subset of feasible nodes for speed.
- Scheduling is based on **requests**, not actual usage.
- Pending reasons visible in `kubectl describe pod` Events: `0/10 nodes are available: 3 Insufficient cpu, 4 node(s) had untolerated taint {...}, 3 node(s) didn't match Pod's node affinity/selector.`

## 2.3.4 kube-controller-manager

**In plain English:** the controller manager is **one program that runs dozens of small controllers**, each responsible for one kind of object, each running the reconcile loop from §2.1.

**Examples:**
| Controller | Loop in plain words |
|---|---|
| **ReplicaSet** | "Want 3 Pods with label app=web; there are 2 → create 1." |
| **Deployment** | "The template changed → create a new ReplicaSet and gradually shift Pods to it." |
| **Node** | "A node hasn't sent a heartbeat for ~40 s → mark it NotReady, and later evict its Pods." |
| **Job** | "Run this task until it succeeds N times." |
| **EndpointSlice** | "Keep the list of healthy Pod IPs behind each Service up to date." |
| **Namespace / ServiceAccount / PV** | Housekeeping controllers |

**Ownership and cleanup (`ownerReferences`):** when a controller creates an object, it stamps it with "I belong to X." If X is deleted, the **garbage collector** deletes the children. That is why deleting a Deployment also deletes its ReplicaSets and Pods.

**Finalizers:** a "do not delete me until cleanup is finished" flag. An object with a finalizer stays in `Terminating` until its controller finishes cleanup and removes the flag. If that controller is broken, objects get stuck in Terminating: a very common real-world symptom.

**Leader election:** you run 3 copies for HA, but only **one is active** at a time (the one holding a lease) to avoid two copies making conflicting decisions.


**Diagram: Ownership chain and garbage collection**

```mermaid
flowchart TD
  D["Deployment"] -->|"owns"| RS1["ReplicaSet new"]
  D -->|"owns, scaled to 0"| RS0["ReplicaSet old"]
  RS1 --> P1["Pod"]
  RS1 --> P2["Pod"]
  RS1 --> P3["Pod"]
  GC["Garbage collector follows ownerReferences: delete Deployment cascades down"] -.-> D
```

A single binary running many controllers (each a reconcile loop): **Deployment, ReplicaSet, StatefulSet, DaemonSet, Job, CronJob, Node (lifecycle/eviction), Endpoints/EndpointSlice, ServiceAccount, Namespace, PV/PVC binder, GarbageCollector, TTL, HPA, ResourceQuota, Certificate signing...**
- **Leader election** (via a `Lease` object) → only one active instance in HA.
- Uses **informers** (shared watch + local cache + workqueue) → minimal API load.
- **Garbage collector** uses `ownerReferences`: deleting a Deployment cascades to ReplicaSets → Pods (`propagationPolicy: Foreground | Background | Orphan`). **Finalizers** block deletion until a controller cleans up (a classic "stuck Terminating" cause).

## 2.3.5 cloud-controller-manager

**In plain English:** the part that talks to your cloud provider (AWS/GCP/Azure). When you create a Service of `type: LoadBalancer`, it is this component that asks the cloud to create a real load balancer. When a VM disappears from the cloud, it deletes the matching Node object. It exists so that cloud-specific code is separate from core Kubernetes.

Cloud-specific loops split out of core: Node controller (delete Node when VM gone), Route controller, **Service controller (creates cloud load balancers for `type: LoadBalancer`)**.

---

[← Previous: 2.2 Cluster architecture](../02_architecture/02_cluster_architecture.md) | [Index](../README.md) | [Next: 2.4 Node components →](../02_architecture/04_node_components.md)
