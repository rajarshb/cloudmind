[← Back to index](../README.md)

# 4.7 DaemonSet (one pod per (matching) node)

## Understanding DaemonSets (plain English)

**In plain English:** a DaemonSet makes sure **exactly one copy of a Pod runs on every node** (or every node matching a rule). Add a node → the Pod appears on it automatically. Remove a node → its Pod goes away.

> **Analogy: a security guard in every building.** Whenever a new building is added to the campus, a guard is automatically assigned to it.

**Typical uses:** things that are needed **per machine**:
- networking agents (the CNI plugin itself, kube-proxy),
- log collectors (Fluent Bit, Vector) reading each node's log files,
- monitoring agents (node-exporter),
- storage drivers (CSI node plugins), security agents (Falco), GPU drivers.

**Important details:**
- To run on special nodes (tainted control-plane or GPU nodes) a DaemonSet needs matching **tolerations**; to run on only some nodes use `nodeSelector`/affinity.
- DaemonSet Pods consume resources on **every** node. A 200 MB agent across 500 nodes is 100 GB: size them carefully (this "DaemonSet tax" matters for cost and capacity).
- Updates roll node by node, controlled by `maxUnavailable`, so you can upgrade agents safely.
- Usually `priorityClassName: system-node-critical` so they are not evicted first.


**Diagram: DaemonSet placement**

```mermaid
flowchart TB
  DS["DaemonSet controller"] --> N1["Node 1: pod"]
  DS --> N2["Node 2: pod"]
  DS --> N3["Tainted node: pod only if toleration present"]
  DS --> N4["New node joins: pod created automatically"]
  DS -.->|"nodeSelector or nodeAffinity limits nodes"| N5["Excluded node"]
```

Use cases: CNI agents, kube-proxy, log shippers (Fluent Bit), node-exporter, CSI node plugins, security agents, GPU drivers.

```yaml
apiVersion: apps/v1
kind: DaemonSet
metadata: {name: node-agent, namespace: kube-system}
spec:
  selector: {matchLabels: {app: node-agent}}
  updateStrategy:
    type: RollingUpdate
    rollingUpdate: {maxUnavailable: 10%}     # speed up large-cluster rollouts; maxSurge possible
  template:
    metadata: {labels: {app: node-agent}}
    spec:
      priorityClassName: system-node-critical     # survive eviction/preemption pressure
      tolerations:
      - operator: Exists                          # run on tainted nodes too (incl. control plane)
      hostNetwork: true                           # often used by networking/monitoring agents
      hostPID: false
      containers:
      - name: agent
        image: example/agent:1.0
        resources: {requests: {cpu: 50m, memory: 64Mi}, limits: {memory: 128Mi}}
        volumeMounts:
        - {name: varlog, mountPath: /var/log, readOnly: true}
      volumes:
      - {name: varlog, hostPath: {path: /var/log}}   # hostPath = security-sensitive!
```
Facts/gotchas:
- DaemonSet pods get tolerations automatically for `not-ready`, `unreachable`, `disk-pressure`, `memory-pressure`, `pid-pressure`, `unschedulable`, (and `network-unavailable` if hostNetwork). They are scheduled by the **default scheduler** using node affinity (since 1.12).
- Limit to subset with `nodeSelector` / `nodeAffinity`.
- Their resource requests **consume node allocatable on every node**: a 200 MiB DaemonSet on 1,000 nodes = 200 GiB total. Size carefully; a major cost/capacity lever.
- `kubectl rollout status ds/...`, `maxUnavailable`, and `minReadySeconds` control rollout blast radius.
- Nodes drain: `kubectl drain` ignores DaemonSet pods only with `--ignore-daemonsets`.

---

[← Previous: 4.6 StatefulSet (stateful apps: DBs, Kafka, ZooKeeper, etcd)](../04_workloads/06_statefulset_stateful_apps_dbs_kafka_zookeeper.md) | [Index](../README.md) | [Next: 4.8 Job & CronJob →](../04_workloads/08_job_and_cronjob.md)
