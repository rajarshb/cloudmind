[← Back to index](../README.md)

# Diagram Index

All Mermaid diagrams are marked with a bold **Diagram:** caption. Quick finder by topic:

| Topic | Where |
|---|---|
| What a container is, layers, runtime stack, Docker bridge | §1.1, §1.4, §1.5, §1.6 |
| Reconcile loop, cluster architecture, API lifecycle, scheduler, etcd write, node failure, PKI | §2 |
| Label wiring | §3.1 |
| Pod phases, container states, graceful shutdown, probes, rolling update, StatefulSet, DaemonSet, Job/CronJob, PDB/drain | §4 |
| Config delivery, secret patterns, allocatable, QoS, OOM vs eviction vs preemption | §5 |
| Placement, taints, topology spread, preemption, pending-pod debugging | §6 |
| Autoscaling layers, HPA loop, CA, Karpenter | §7 |
| Network model, CNI ADD, same-node and cross-node paths, dataplane choice, egress, iptables walk, extTrafficPolicy, service/LB/ingress flows, Gateway API, CoreDNS, ndots, conntrack race, NodeLocal, DNS tree, NetworkPolicy, network debug tree, mesh | §8 |
| PV/PVC, CSI provisioning | §9 |
| Defense in depth, workload identity, RBAC objects and evaluation, escalation paths, admission, attack chain | §10 |
| Observability, troubleshooting method, pod triage | §11 |
| Upgrades, etcd recovery, multi-region, GitOps, operator loop | §12 |
| IDP and spike-autoscaling designs | §13.4 |
| Controller decision flow | §14.1 |
| Informers, watch/410, leader election, APF, kubeadm, TLS bootstrap, Helm, exec path, kubelet sync, end-to-end path | §15 |

*Verification note*: Items tagged **[verify]** are fast-moving; confirm against official docs/release notes for your exact version. Kubernetes behavior and defaults can change between releases.

---

[← Previous: 15.10 Request path from the internet to a database call (whole-system view)](../15_advanced_internals/10_request_path_from_the_internet_to_a_database.md) | [Index](../README.md)
