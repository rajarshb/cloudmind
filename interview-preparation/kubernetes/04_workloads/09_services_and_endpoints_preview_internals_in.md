[← Back to index](../README.md)

# 4.9 Services & Endpoints (preview; internals in Part 8)

**Preview (full explanation in §8.8):** Pods have unstable IPs. A **Service** is a stable name plus virtual IP in front of a changing group of Pods chosen by label. The types differ in *who can reach it*: **ClusterIP** (inside the cluster only), **NodePort** (also on a port of every node), **LoadBalancer** (also via a cloud load balancer with a public address), **ExternalName** (a DNS alias to an outside name), and **headless** (no virtual IP; DNS returns the Pod IPs).

| Type | What it does |
|---|---|
| `ClusterIP` (default) | Virtual IP reachable only in-cluster |
| `NodePort` | Opens port 30000-32767 on **every node** → ClusterIP |
| `LoadBalancer` | Cloud LB → NodePort (or direct-to-pod with some CNIs) → ClusterIP |
| `ExternalName` | DNS CNAME to external host (no proxying) |
| Headless (`clusterIP: None`) | No VIP; DNS returns pod IPs |

---

[← Previous: 4.8 Job & CronJob](../04_workloads/08_job_and_cronjob.md) | [Index](../README.md) | [Next: 4.10 Other core objects →](../04_workloads/10_other_core_objects.md)
