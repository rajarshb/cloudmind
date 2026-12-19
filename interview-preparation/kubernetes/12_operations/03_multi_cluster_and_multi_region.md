[← Back to index](../README.md)

# 12.3 Multi-cluster and multi-region

**Why run more than one cluster?** to limit the **blast radius** of mistakes, to serve users from nearby regions, to separate environments/teams/regulated workloads, to stage upgrades, and to stay within scale limits (upstream tests up to ~5,000 nodes).

**The hard part is not the clusters, it is the *state*:** stateless web tiers replicate easily; databases need replication with trade-offs between consistency, latency and cost (RPO/RTO). Typical patterns: **active-active** (all regions serve traffic), **active-passive** (a standby region takes over), **pilot light** (minimal standby that can be scaled up). Traffic is steered with GeoDNS/anycast/global load balancers with health checks. Treat clusters as **cattle**: reproducible from Git, no hand-made snowflakes.


**Diagram: Multi-region active-active**

```mermaid
flowchart TB
  U["Users"] --> G["Global traffic: GeoDNS, Anycast or global LB with health checks"]
  G --> R1["Region A cluster: 3 AZ"]
  G --> R2["Region B cluster: 3 AZ"]
  R1 <-->|"MCS, ClusterMesh or mesh"| R2
  R1 --> DB1[("DB region A")]
  R2 --> DB2[("DB region B")]
  DB1 <-->|"replication: RPO and RTO tradeoff"| DB2
  GIT["Git: single source of truth"] --> AC["Argo CD or Flux fleet"] --> R1
  AC --> R2
```

Why: blast radius, regional HA, data residency, tenant isolation, scale limits (~5,000 nodes / 150k pods / 300k containers tested upstream limits), upgrade safety.
| Pattern | Notes |
|---|---|
| **Cluster per env/team/region** + GitOps fleet mgmt | Argo CD ApplicationSets, Flux, Cluster API, Rancher, Fleet |
| **Global traffic management** | GeoDNS (Route53/Cloud DNS), Anycast LBs, Global Accelerator, Cloudflare; health-checked failover |
| **Multi-cluster Services** | MCS API (`ServiceExport`/`ServiceImport`), Cilium ClusterMesh, Istio multi-cluster, Submariner, Skupper |
| **Federation / workload placement** | Karmada, Open Cluster Management, Liqo |
| **State** | The hard part: multi-region DB (Spanner/Cockroach/Aurora Global/Cassandra), async replication RPO/RTO tradeoffs |
| **Active-active vs active-passive vs pilot-light** | Choose by RTO/RPO/cost/complexity |
Design: treat clusters as **cattle**; everything reproducible from Git; no snowflake state; DR drills.

---

[← Previous: 12.2 etcd operations & disaster recovery](../12_operations/02_etcd_operations_and_disaster_recovery.md) | [Index](../README.md) | [Next: 12.4 GitOps & delivery →](../12_operations/04_gitops_and_delivery.md)
