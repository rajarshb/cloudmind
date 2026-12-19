[← Back to index](../README.md)

# Check yourself (Parts 3-4)

1. *What are `spec` and `status`?* → Desired state (you write) vs observed state (Kubernetes writes).
2. *How does a Service know which Pods to send traffic to?* → Label selector; only Ready Pods.
3. *Why use a Deployment rather than a bare Pod?* → A controller recreates Pods, gives rolling updates and rollback.
4. *What do maxSurge and maxUnavailable mean?* → Extra Pods allowed above / Pods allowed missing during an update.
5. *Liveness vs readiness vs startup?* → Restart if dead / remove from traffic if not ready / protect slow boot.
6. *Why do rolling updates sometimes cause 502 errors, and how to fix?* → Endpoint removal races SIGTERM; add preStop sleep, handle SIGTERM, adequate grace period.
7. *When use StatefulSet / DaemonSet / Job?* → Stable identity+storage / one Pod per node / run to completion.
8. *What does a PDB with minAvailable equal to replicas do to node drains?* → Blocks them forever.

---

[← Previous: 4.10 Other core objects](../04_workloads/10_other_core_objects.md) | [Index](../README.md) | [Next: 5.1 ConfigMap →](../05_config_secrets_resources/01_configmap.md)
