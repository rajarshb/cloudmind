[← Back to index](../README.md)

# 13.3 Scenario-based Q&A (production incidents), the core of Senior/Principal loops

## S1. "All pods in the cluster suddenly can't resolve DNS."
**Approach**: (1) Scope: all pods / one node / one namespace? (2) CoreDNS pods/Service/endpoints healthy? (3) Direct to CoreDNS pod IP vs service IP (separates CoreDNS from kube-proxy/CNI). (4) Recent changes: Corefile edit, NetworkPolicy default-deny added (no DNS egress), CNI upgrade, node image, kernel, security group. (5) Logs: `loop detected`, `SERVFAIL`, upstream timeouts. (6) Metrics: SERVFAIL/NXDOMAIN rates, latency, cache hits.
**Mitigation**: roll back change; restart/scale CoreDNS; add NodeLocal DNSCache; fix forward target. **Prevent**: DNS SLO/alerts, synthetic checks, canary Corefile changes, policy tests including DNS.

## S2. "Deployment rolled out but users see 502s for 30 s during every deploy."
Endpoint removal race + no draining: add `preStop: sleep 10`, handle SIGTERM (stop accepting, finish), `terminationGracePeriodSeconds` > drain, readiness probe, `maxUnavailable: 0`, ALB/NLB deregistration delay (set ≤ grace), pod-readiness-gates for LB (AWS LBC), keepalive timeout > LB idle timeout alignment. Validate with load test during rollout.

## S3. "Node went NotReady; pods stuck Terminating; StatefulSet pod not rescheduled."
Explain at-most-one semantics; node truly dead? Confirm via cloud console; delete the Node object / use non-graceful shutdown taint `node.kubernetes.io/out-of-service` (GA 1.28) so pods force-deleted and volumes detach; `kubectl delete pod --force --grace-period=0` only when sure node is gone (otherwise two writers on same data). Then investigate root cause (kubelet logs, PLEG, disk, OOM, network).

## S4. "Pod is Pending with 'Insufficient memory' but nodes show lots of free memory in `top`."
Scheduler uses **requests**, not usage. Over-requested workloads (low utilization, high requests) → right-size via VPA recs; check `describe node` Allocated; fix daemonset overhead; bin-packing; Karpenter/CA; quotas.

## S5. "Cluster autoscaler not adding nodes although pods Pending."
Check: pod fits any node group's template (taints, labels, zone, GPU), ASG max size, cloud quota/capacity (InsufficientInstanceCapacity), CA logs/status configmap (`kubectl -n kube-system get cm cluster-autoscaler-status`), unschedulable reasons CA can't fix (affinity/PVC zone), pods with `safe-to-evict` irrelevant for scale-up, expander misconfig, IAM permissions.

## S6. "API server latency spiked; controllers lagging."
etcd fsync/db size; APF metrics (`apiserver_flowcontrol_rejected_requests_total`), identify top clients via audit logs / `apiserver_request_total` by user-agent; runaway controller listing all pods every second (missing informer), webhook slow, CRD explosion; mitigate: throttle/stop offender, increase APF limits for system flows, scale apiserver, defrag etcd; long-term: client-side rate limiting, pagination, watch caches, shard clusters.

## S7. "CrashLoopBackOff only in production, fine in staging."
Compare config diffs (env, secrets, mounted files), resource limits (OOM), network policies, IAM/permissions, dependency versions, data volume/size, arch/OS, security context (readOnlyRootFilesystem/non-root PSA → app writes to disk), `logs --previous`, `describe` exit code; use `kubectl debug` copy of pod with different command (`--copy-to`).

## S8. "Random 5 s latency/timeouts on outbound calls."
DNS conntrack race (A/AAAA), ndots amplification, CoreDNS overloaded/throttled, AWS resolver packet limits; fixes: NodeLocal DNSCache, `single-request-reopen`, FQDN with trailing dot, `ndots:2`, scale CoreDNS, ensure CoreDNS has no CPU limit throttling.

## S9. "A single node's pods all have network issues."
CNI agent crash on that node, conntrack table full, MTU mismatch on node NIC, node SG, kernel/NIC driver issue, ENI attach limit, iptables lock contention, stale kube-proxy; check `dmesg`, `ip -s link`, agent logs, `conntrack -S`; cordon+drain and replace node (cattle), then root cause.

## S10. "etcd database space exceeded; cluster read-only."
Alarm `NOSPACE`; compact to latest revision, defrag each member sequentially, disarm alarm; find bloat source (events, helm secrets, CR objects from a runaway operator); raise quota (max ~8 GiB recommended); add alerts at 70 %; limit Helm history `--history-max`; event TTL; prevent controller loops creating objects.

## S11. "Expired certificates; kubectl says x509: certificate has expired."
`kubeadm certs check-expiration`; renew; restart static pods/kubelets; copy new admin.conf; verify kubelet client cert rotation; if kubelet cert expired and kubelet can't auth: `kubeadm`/manual CSR approval flow. Prevent: monitoring + calendar + auto-rotation + upgrades (kubeadm upgrade renews certs).

## S12. "After adding a default-deny NetworkPolicy, everything broke."
Missing DNS egress, missing allow from ingress controller namespace, missing monitoring scrapes (Prometheus), missing kube-apiserver egress for operators, health-probe behavior (node→pod kubelet probes typically allowed, CNI-dependent). Roll out policies in **audit/observe mode** first (Cilium policy audit, Calico staged policies), then enforce progressively.

## S13. "Image pull rate-limited; many pods ImagePullBackOff after a node scale-up."
Docker Hub anonymous limits: use authenticated pulls, pull-through cache/mirror (ECR PTC/Harbor), pre-pulled images in AMI, imagePullPolicy IfNotPresent, regional registry, image streaming (GKE), stagger scale-up, kubelet `serializeImagePulls`/`maxParallelImagePulls` tuning.

## S14. "Memory leak suspected: pods restart every ~6 h with OOMKilled."
Graph working_set over time; confirm trend vs cgroup limit; heap dumps / pprof / `jcmd`, native memory tracking; check cache growth, unbounded buffers, goroutine leaks, connection leaks; mitigate with limit raise + rolling restart cron (temporary), alerts; fix root cause; use canary of fix with comparison.

## S15. "Production outage after a Helm upgrade; how do you roll back and prevent recurrence?"
`helm rollback` (or Argo/Flux revert Git); note Helm doesn't revert CRDs/PVC changes/hooks side-effects; DB migrations. Prevention: `helm diff`, staging, `--atomic --wait --timeout`, progressive delivery, SLO-based automated rollback, change freeze windows, canary clusters, policy checks in CI (kubeconform, conftest, kube-linter).

## S16. "One tenant's batch jobs starve others."
ResourceQuotas + LimitRanges, PriorityClasses, separate node pools (taints), Kueue fair-share, namespace-level `LimitRange`, preemption policy `Never` for batch, pod/connection limits, API priority and fairness for noisy clients, cost allocation.

## S17. "Cross-AZ data transfer costs are exploding."
Identify via VPC flow logs/CNI metrics; enable topology-aware routing (`trafficDistribution: PreferClose` / topology hints), zone-local caches, spread but keep chatty services co-located, use zonal DNS/LB affinity, avoid cross-AZ replication where not needed, check NAT gateway paths, S3/ECR VPC endpoints.

## S18. "Node disk fills up; pods evicted."
`kubectl describe node` DiskPressure; `du` on `/var/lib/containerd`, `/var/log/pods`; causes: unbounded container logs (set log rotation `containerLogMaxSize/MaxFiles`), emptyDir abuse, image garbage (kubelet image GC thresholds 85/80), core dumps, overlay leaks; add ephemeral-storage requests/limits, separate disks, alert on node fs 80 %.

## S19. "kube-proxy/conntrack table full: `nf_conntrack: table full, dropping packet`."
Raise `net.netfilter.nf_conntrack_max` (+hashsize), reduce timeouts (`nf_conntrack_tcp_timeout_established` default 5 days (432000 s)! kube-proxy sets lower), connection reuse, NOTRACK for DNS (NodeLocal), eBPF dataplane, identify chatty clients, scale nodes.

## S20. "Pods stuck in Terminating after node reboot / volume won't detach."
Check finalizers, volume attachments (`kubectl get volumeattachments`), CSI node plugin health, kubelet logs for unmount errors, processes in D state on NFS; escalate: force delete + clean VolumeAttachment after confirming node state.

## S21. "Thundering herd after cluster/AZ recovery."
Pods restart simultaneously → DB/caches overloaded. Use startup jitter, gradual rollout (`maxSurge`), connection pool limits, retry with exponential backoff+jitter, circuit breakers, queue-based load leveling, pre-scaled dependencies, `podManagementPolicy: OrderedReady` where needed, PriorityClasses.

## S22. "Security incident: a pod is compromised/crypto-mining."
Contain (NetworkPolicy isolate / label quarantine, cordon node, don't delete evidence immediately), snapshot disk/memory, revoke SA tokens/rotate secrets, check audit logs for API use, cloud CloudTrail for IMDS creds, find entry (vuln image), scan fleet for same image, patch, redeploy, review RBAC/PSA/egress controls, postmortem.

## S23. "Move from ingress-nginx (retiring) to Gateway API with zero downtime."
Inventory annotations/features used; choose implementation (Envoy Gateway, Cilium, Istio, Traefik, cloud native, NGINX Gateway Fabric); deploy in parallel with separate LB; replicate routes (HTTPRoute), test with host header/`--resolve`; weighted DNS shift (Route53 weights) or LB target shift; monitor SLOs; rollback via DNS weight; decommission after soak.

## S24. "Stateful workload (Kafka/Postgres) on K8s: node drain causes quorum loss."
PDB `maxUnavailable: 1` per cluster, anti-affinity/spread across zones, `OrderedReady` + partitioned updates, readiness reflecting replication health, upgrade one AZ at a time, operator-managed switchovers, topology-aware PV, local PV considerations (data gone if node replaced), backups & restore drills.

## S25. "Cluster at 3,000 nodes shows scheduling latency and API throttling."
Check scheduler throughput (`scheduler_pending_pods`, e2e latency), `percentageOfNodesToScore`, inter-pod affinity cost, large LISTs, etcd tuning (separate events etcd, SSD), APF, controller concurrency flags, kubelet `--kube-api-qps/burst`, pod churn (Jobs), EndpointSlice size, CoreDNS scaling; consider sharding into multiple clusters (cell architecture).

---

[← Previous: 13.2 Intermediate/Senior deep-dive questions](../13_interview_prep/02_intermediate_senior_deep_dive_questions.md) | [Index](../README.md) | [Next: 13.4 System-design questions (Staff / Principal level) →](../13_interview_prep/04_system_design_questions_staff_principal_level.md)
