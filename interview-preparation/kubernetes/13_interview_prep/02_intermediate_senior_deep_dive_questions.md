[← Back to index](../README.md)

# 13.2 Intermediate/Senior deep-dive questions

**Q31. Walk through a packet from Pod A to Pod B on a different node via a Service.** Use Flow 1 (§8.10): DNS → ClusterIP → DNAT in kube-proxy chains → route → VXLAN encapsulation or native route → remote node → veth → pod; conntrack reverses on reply.

**Q32. kube-proxy iptables vs IPVS vs nftables vs eBPF: trade-offs?** iptables: simple, O(n) rule scan & full-sync updates → slow at 10k+ services. IPVS: O(1) lookup, more LB algorithms, needs modules. nftables: atomic, set-based, modern successor (GA 1.33). eBPF (Cilium): bypasses netfilter/conntrack, socket LB, best perf/observability; kernel requirements and operational expertise.

**Q33. How does Calico differ from Flannel and Cilium?** Flannel: simple overlay, no NetworkPolicy. Calico: routed/BGP or overlay, iptables/eBPF, rich policy. Cilium: eBPF, identity-based L3-L7 policy, kube-proxy replacement, Hubble.

**Q34. Pods can't schedule: "Too many pods" on EKS. Why?** VPC CNI IP-per-ENI limits → `maxPods`; fix with prefix delegation / larger instances / custom networking / different CNI mode.

**Q35. Why do gRPC connections not load balance across pods?** kube-proxy balances **connections**, gRPC uses a single long-lived HTTP/2 connection → use headless Service + client-side LB (`round_robin`), L7 proxy (Envoy/Linkerd/Istio), or Gateway/Ingress with gRPC support, `maxConnectionAge` on servers.

**Q36. What causes "connection reset"/502 during rolling updates?** Endpoint propagation race vs SIGTERM; apps that don't drain; keepalive to dying pods; fix with preStop sleep, readiness flip on SIGTERM, grace period, `maxUnavailable: 0`, connection draining at LB, short keepalive.

**Q37. How do you debug high p99 latency in a pod with low average CPU?** CFS throttling (cpu.stat), GC pauses, DNS ndots, conntrack, noisy neighbor, cross-AZ calls, thread pool saturation, retries/timeouts; tools: PromQL throttling ratio, `perf`, flame graphs, tracing.

**Q38. JVM in containers: pitfalls?** Heap vs container limit (use `-XX:MaxRAMPercentage`, container-aware JVM), non-heap memory (metaspace, threads, direct buffers), CPU limit → `availableProcessors` → GC/thread pool sizing, GC pauses throttled by CFS quota, slow startup vs probes (startupProbe).

**Q39. A pod is OOMKilled but app metrics show low heap. Why?** Page cache/tmpfs/`emptyDir: Memory`, native memory, thread stacks, memory-mapped files, sidecars sharing... (limit is per container; check `memory.stat`).

**Q40. Explain the pod eviction vs OOMKill vs preemption.** §5.5.

**Q41. How do you design RBAC for 50 teams?** IdP groups → namespaces per team/env; RoleBindings of `edit`/custom role per ns; platform team ClusterRoles for cluster-scoped read; deny dangerous verbs (exec in prod, secrets list) with break-glass; SA per workload; policy-as-code; GitOps; audit & periodic access review; avoid `cluster-admin` standing access.

**Q42. How do you secure the supply chain end-to-end?** §10.5: trusted base, scan, SBOM, sign (cosign), attest (SLSA), admission verification, registry allow-list, digest pinning, least-priv runtime, patch cadence.

**Q43. Why would `kubectl get pods` hang or be slow?** apiserver overloaded/APF throttling, etcd slow, huge LIST (cluster with 100k objects), webhook latency, network/LB issues, auth plugin (exec) slow, client throttling (`--request-timeout`, `-v=6` to see).

**Q44. How do admission webhooks break clusters?** `failurePolicy: Fail` and unavailable webhook; circular dependency (webhook pods can't be created because the webhook is down); high latency adds to every write; fix: exclusions, HA, timeouts, ValidatingAdmissionPolicy.

**Q45. What is the difference between `Recreate` and `RollingUpdate`?** Downtime vs overlap; use Recreate when two versions can't coexist (schema/ singleton/ RWO volume).

**Q46. Design a safe database schema migration with Kubernetes deploys.** Expand/contract (backward-compatible migrations), run migrations as a Job/Helm hook/init (with lock), decouple from app rollout, feature flags, canary, rollback plan that doesn't need DB rollback.

**Q47. How do you handle graceful shutdown for WebSocket/long-lived connections?** Long `terminationGracePeriodSeconds`, send close frames / reconnect hints, drain at LB, connection age limits, client retry with jitter.

**Q48. How does the scheduler decide among nodes?** Filter → score → select (§2.3.3). Tuning: scoring strategies (LeastAllocated vs MostAllocated for bin-packing), spreads, affinities, `percentageOfNodesToScore`.

**Q49. Why might two replicas land on the same node despite anti-affinity?** `preferred` is soft; labels mismatch; topologyKey missing label; rollout surge; scheduler cache lag; `required` but old pods' labels differ; DaemonSet/others. Prefer `topologySpreadConstraints` with `DoNotSchedule` for hard guarantees.

**Q50. Explain how `kubectl exec` works.** kubectl → apiserver (SPDY/WebSocket upgrade, authZ `pods/exec`) → kubelet:10250 → CRI streaming server → runtime execs process in container namespaces. Audit logs show it.

**Q51. How are Secrets mounted and how do updates propagate?** tmpfs volumes updated by kubelet sync; env not updated; subPath not updated.

**Q52. How does Kubernetes handle node failure?** Lease heartbeat stops → NotReady/Unknown → taints `unreachable:NoExecute` → pods evicted after 300 s → controllers recreate elsewhere. RWO volume attach conflicts may delay stateful workloads. Tune `tolerationSeconds` for faster failover (tradeoff: flapping).

**Q53. How would you run Kubernetes on bare metal and expose LoadBalancer Services?** MetalLB (L2/BGP), Cilium LB-IPAM/BGP, kube-vip; ingress/Gateway on top; storage via Ceph/Rook/Longhorn; cluster-api/Metal3/Talos.

**Q54. What are cgroup v2 benefits for K8s?** Unified hierarchy, PSI, better memory accounting (memory.high/min, memory QoS), safer eBPF integration, in-place resize support.

**Q55. How do you rotate certificates with zero downtime?** Managed offerings auto; kubeadm `certs renew` + restart static pods; kubelet rotation enabled; cert-manager for workloads; monitor expiry metrics; practice in staging.

---

[← Previous: 13.1 Fundamentals: rapid-fire (Senior baseline)](../13_interview_prep/01_fundamentals_rapid_fire_senior_baseline.md) | [Index](../README.md) | [Next: 13.3 Scenario-based Q&A (production incidents), the core of Senior/Principal loops →](../13_interview_prep/03_scenario_based_qanda_production_incidents_the.md)
