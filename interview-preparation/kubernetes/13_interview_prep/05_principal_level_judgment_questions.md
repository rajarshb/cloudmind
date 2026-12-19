[← Back to index](../README.md)

# 13.5 Principal-level "judgment" questions
1. **When NOT to use Kubernetes?** Small team/simple app (PaaS/serverless suffice), strict ultra-low-latency/real-time on specialized HW, heavy stateful DB without expertise, org lacks platform capacity; K8s adds a large operational/cognitive surface.
2. **One big cluster vs many small clusters?** Big: better bin-packing, fewer control planes, simpler ops; risks: blast radius, noisy neighbors, upgrade risk, scale limits. Many: isolation, regional proximity, staged upgrades; costs: fleet-management complexity, fragmentation, cross-cluster comms. Typical answer: **cells**, per env/region/criticality, standardized and automated.
3. **How do you decide build vs buy for platform components (e.g., service mesh, ingress, observability)?** TCO, team skills, lock-in, roadmap risk (e.g., ingress-nginx retirement, Weave Net end), SLA needs, security posture, exit strategy.
4. **How do you drive adoption of platform standards without becoming a bottleneck?** Paved roads with self-service, guardrails over gates, clear SLAs, product mindset, internal customers, measure DORA/NPS, deprecation process with migration tooling.
5. **How do you manage risk of Kubernetes upgrades/deprecations org-wide?** Fleet inventory, automated API-deprecation detection, N-1 policy, calendar, canary rings, ownership, error budgets for platform.
6. **What are the failure domains you design for?** Pod, node, AZ, region, cluster control plane, dependency (DNS, registry, IdP, secrets store, cloud API), human error (bad deploy/config), and **control-plane-independent** data plane resilience (workloads must survive API server outage; avoid hard dependency of data path on control plane; static stability).
7. **Explain "static stability" for Kubernetes.** Running pods/serving traffic continue if control plane is down; don't design apps/autoscalers/mesh that need API server at request time; keep capacity pre-provisioned for AZ loss instead of relying on autoscaling at failure time.
8. **How would you reduce MTTR for K8s incidents?** Runbooks, golden dashboards, SLO alerts, standardized labels/ownership, one-click rollback, audit/change events on timeline, game days/chaos, tracing, `kubectl debug` access paths with break-glass, postmortem culture.
9. **How do you reason about etcd/APIserver scaling limits when designing a 10k-node environment?** Don't; shard into cells: upstream-tested limits (5k nodes), object counts, watch fan-out, event churn, separate etcd for events, APF tuning, controller QPS, avoid per-node/per-pod CRs at scale.
10. **Explain trade-offs of overlay vs native routing CNIs for a bank.** Native/VPC IPs: performance, SG per pod, visibility, compliance tracing; costs: IP exhaustion & planning. Overlay: IP conservation, portability; costs: MTU, perf, observability. eBPF/Cilium adds policy identity, encryption (WireGuard), flow logs; require kernel baseline.
11. **Kubernetes isn't a security boundary: argue for/against.** Namespaces/RBAC provide logical separation but share kernel/etcd/control plane; for hostile multi-tenancy use sandboxed runtimes, separate clusters/accounts, strong policy; for same-org teams soft multi-tenancy is OK with hardening.
12. **Tell me about a time a Kubernetes design decision of yours failed.** Prepare 3 STAR stories: incident you led, platform migration, cost reduction, security hardening; include metrics and what you changed.

---

[← Previous: 13.4 System-design questions (Staff / Principal level)](../13_interview_prep/04_system_design_questions_staff_principal_level.md) | [Index](../README.md) | [Next: 13.6 Hands-on / live-coding style tasks to practice (often in SRE loops) →](../13_interview_prep/06_hands_on_live_coding_style_tasks_to_practice.md)
