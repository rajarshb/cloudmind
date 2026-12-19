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

### Figures (animated SVG and illustrations)

| Figure | Type | Where |
|---|---|---|
| Virtual machines vs containers | Illustration | §1.1 |
| Anatomy of a container: four tricks around one process | Illustration | §1.1 |
| CPU limits and throttling: why p99 latency spikes while 'CPU looks fine' | Animated | §1.3 |
| Image layers, copy-on-write, and why data must live in volumes | Illustration | §1.4 |
| The reconciliation loop: how Kubernetes self-heals | Animated | §2.1 |
| Kubernetes in one picture | Illustration | §2.2 |
| What happens after `kubectl apply -f deployment.yaml` | Animated | §2.2 |
| etcd write path: majority (quorum) before 'committed' | Animated | §2.3.1 |
| How the scheduler picks a node: FILTER then SCORE | Animated | §2.3.3 |
| Graceful shutdown: why you need a preStop sleep | Animated | §4.2 |
| Startup, readiness and liveness probes on a timeline | Animated | §4.3 |
| Rolling update with zero downtime | Animated | §4.5 |
| QoS classes: who is evicted first when a node runs out of memory? | Illustration | §5.5 |
| Autoscaling: HPA adds Pods, a node autoscaler adds a node | Animated | §7.1 |
| CIDR in pictures: how the cluster slices its IP address space | Illustration | §0.5 |
| Pod → Pod on the same node: veth cable + bridge | Animated | §8.4 |
| Pod → Pod across nodes with an overlay (VXLAN) | Animated | §8.5 |
| How a Service load-balances: the ClusterIP is a fake address | Animated | §8.8 |
| The whole journey of one request, from browser to database | Animated | §8.10 |
| One lookup becomes ~10 DNS queries: the ndots:5 trap | Animated | §8.12 |
| NetworkPolicy: a firewall for Pods (allow-list) | Animated | §8.13 |
| Dynamic storage: from a claim to a real disk | Animated | §9.1 |
| RBAC: who (subject) gets which job description (role) where (scope) | Illustration | §10.3 |

*Verification note*: Items tagged **[verify]** are fast-moving; confirm against official docs/release notes for your exact version. Kubernetes behavior and defaults can change between releases.

---

[← Previous: 15.10 Request path from the internet to a database call (whole-system view)](../15_advanced_internals/10_request_path_from_the_internet_to_a_database.md) | [Index](../README.md)
