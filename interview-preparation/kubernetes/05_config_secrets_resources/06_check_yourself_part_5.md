[← Back to index](../README.md)

# Check yourself (Part 5)

1. *Are Kubernetes Secrets encrypted?* → Only base64-encoded by default; need etcd encryption + RBAC + ideally an external manager.
2. *Do env-var-based ConfigMap changes reach a running Pod?* → No; needs a restart. Mounted files update eventually.
3. *Request vs limit?* → Reservation used for scheduling and fair share vs hard ceiling.
4. *What happens when CPU limit is exceeded? Memory limit?* → Throttling; OOM kill.
5. *Why can a Pod be Pending when the node shows low CPU usage?* → Scheduler counts requests, not usage.
6. *Which QoS class is evicted first?* → BestEffort.
7. *What is the difference between eviction and OOM kill?* → Kubelet-driven pressure response vs kernel killing a cgroup that exceeded its limit.

---

[← Previous: 5.5 QoS classes & eviction order](../05_config_secrets_resources/05_qos_classes_and_eviction_order.md) | [Index](../README.md) | [Next: 6.1 Placement controls: overview →](../06_scheduling/01_placement_controls_overview.md)
