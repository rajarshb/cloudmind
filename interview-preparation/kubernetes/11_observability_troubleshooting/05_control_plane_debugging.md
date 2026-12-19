[← Back to index](../README.md)

# 11.5 Control-plane debugging

**Key idea:** the control plane is itself an application with its own bottlenecks. A slow API server is usually caused by: a **slow etcd disk**, a **client doing huge list requests** repeatedly, a **slow admission webhook**, or **too many watchers**. Use the API server's own metrics (request latency, API Priority & Fairness rejections) and **audit logs** to find which client is responsible.

- API slow/5xx: check APF metrics (`apiserver_flowcontrol_*`), etcd latency, expensive LISTs without `resourceVersion=0`/pagination (controllers/operators doing full lists), webhooks timing out (`apiserver_admission_webhook_admission_duration_seconds`), too many watches, CRD with huge objects.
- Audit log analysis to find noisy clients (user-agent, verb, resource).
- etcd: `etcdctl endpoint status -w table` (DB size, leader, raft index), alarms, `etcd_server_leader_changes_seen_total`, `etcd_mvcc_db_total_size_in_bytes`, slow fsync warnings in logs ("apply request took too long").
- Scheduler/controller-manager stuck: check leader-election Lease holder (`kubectl -n kube-system get lease`), logs, RBAC.
- "Everything stopped working after cert expiry": `kubeadm certs check-expiration`; kubelet client certs; apiserver→etcd certs.

---

[← Previous: 11.4 Node-level debugging](../11_observability_troubleshooting/04_node_level_debugging.md) | [Index](../README.md) | [Next: SRE vocabulary explained from zero (needed for interviews) →](../11_observability_troubleshooting/06_sre_vocabulary_explained_from_zero_needed_for.md)
