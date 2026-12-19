[← Back to index](../README.md)

# 13.4 System-design questions (Staff / Principal level)

For each: *clarify → capacity → architecture → trade-offs → failure modes → rollout → observability → cost.*

## D1. Design a multi-tenant internal developer platform (IDP) on Kubernetes for 500 engineers / 200 services.

**Diagram: Internal developer platform**

```mermaid
flowchart LR
  DEV["Developer"] --> BS["Backstage template"] --> REPO["Service repo and base chart"] --> CI["CI: build, test, scan, SBOM, sign"] --> GIT["Config repo"] --> ARGO["Argo CD ApplicationSets"]
  ARGO --> DEVC["Dev cluster"]
  ARGO --> STG["Staging cluster"]
  ARGO --> PROD["Prod cells per region"]
  POL["Guardrails: PSA restricted, Kyverno or VAP, quotas, default NetworkPolicy, signed images"] -.-> PROD
  OBS["Platform services: ingress, cert-manager, external-dns, ESO, observability, Karpenter, OpenCost"] -.-> PROD
```

- **Control**: cluster-per-environment/region (prod split into cells), tenants = namespaces (+ team-owned node pools for noisy/regulated).
- **Golden path**: service template (Backstage scaffolder) → repo with Helm/Kustomize base chart (Deployment, HPA, PDB, NetworkPolicy, ServiceMonitor, Gateway route) → CI (build, test, scan, SBOM, sign) → GitOps (Argo CD ApplicationSets) → progressive delivery (Argo Rollouts).
- **Guardrails**: PSA restricted, Kyverno/VAP policies (requests/limits, signed images, no latest, required labels/owner), quotas, default NetworkPolicy, RBAC via IdP groups, workload identity.
- **Platform services**: ingress/Gateway, cert-manager, external-dns, ESO, observability (Prometheus/Mimir, Loki, Tempo, OTel), cost (OpenCost), autoscaling (Karpenter+KEDA), policy reporting.
- **Operating**: upgrade cadence (every minor within 3-4 months of release, canary cluster first), SLOs for platform itself, on-call, self-service docs, deprecation policy, paved vs "off-road" support tiers.
- **Trade-offs**: shared cluster density vs blast radius; abstraction vs flexibility; build vs buy.
- **Metrics of success**: deploy frequency, lead time, change-fail rate, MTTR (DORA), developer NPS, % on golden path, cost per service.

## D2. Design multi-region active-active for a stateless web tier + stateful DB.

**Diagram: Surviving an availability zone failure**

```mermaid
sequenceDiagram
  participant U as Users
  participant LB as Load balancer
  participant A as AZ-a (down)
  participant B as AZ-b
  participant C as AZ-c
  U->>LB: requests
  LB->>A: health check fails
  Note over LB,A: AZ-a removed from rotation
  LB->>B: traffic
  LB->>C: traffic
  Note over B,C: pre-provisioned headroom absorbs the load (static stability)
```

Global LB/GeoDNS → regional clusters (≥3 AZ) each fully independent; per-region data plane; DB: multi-region strongly-consistent (Spanner/Cockroach) or single-writer w/ async replicas + region-affinity (Aurora Global) → define RPO/RTO; session state externalized; idempotent APIs; **region evacuation runbook** (drain via weights); capacity N+1 regions; chaos testing; config/secrets replicated; image registry replicated; GitOps per cluster with progressive regional rollout (canary region first, bake time).

## D3. Design the autoscaling architecture for spiky traffic (10× in 60 s).

**Diagram: Spike autoscaling architecture**

```mermaid
flowchart LR
  T["10x traffic spike"] --> GW["Gateway: rate limit and load shedding"]
  GW --> SVC["Service pods plus headroom pods"]
  SVC --> HPA["HPA on RPS or queue lag, aggressive scaleUp"]
  HPA --> KP["Karpenter or CA with buffer capacity"]
  KP --> IMG["Pre-pulled small images, fast startup"]
  SVC --> DEP["Bounded dependencies: pools, replicas, caches, circuit breakers"]
```

Pre-provisioned headroom (overprovisioning pods/ Karpenter buffer), HPA on RPS/queue lag (not just CPU) with aggressive scaleUp, KEDA for queues, fast pod start (small images, pre-pulled via image cache DaemonSet/streaming, startup probes, warm JIT), load shedding/rate limiting/backpressure at gateway, circuit breakers, predictive/scheduled scaling for known events, bounded dependencies (DB pooling, read replicas, caches), capacity quotas with cloud provider (pre-warm LB, reserved capacity), load testing; observe scale-up latency as an SLI.

## D4. Design secure secret management for 1,000 services across clouds.
Central vault (Vault/cloud SM) w/ per-service identity via **SPIFFE / workload identity** (K8s SA tokens → OIDC → short-lived credentials); dynamic DB creds + TTL; ESO/CSI delivery; envelope encryption of etcd with KMS; no secrets in Git (or SOPS); rotation automation; break-glass; audit & anomaly detection; policy enforcement (no env secrets, scanning); DR for vault (raft snapshots, multi-region); blast-radius segmentation per env.

## D5. Design the upgrade strategy for 100 clusters with <5 min of customer-visible risk.
Ring-based fleet rollout (canary → internal → low-risk → prod rings), automated pre-checks (API deprecations, add-on compat), conformance + synthetic tests, SLO gates to auto-pause, node replacement with surge & PDB-aware drains, version-skew policy, blue/green node pools, Cluster API/Managed upgrade orchestration, rollback = pool-level (control plane can't be downgraded; so test thoroughly & keep rollback by shifting traffic to old cluster), comms & maintenance calendars.

## D6. Design a CI/CD + progressive delivery system with automatic rollback.

**Diagram: CI/CD with progressive delivery**

```mermaid
flowchart LR
  C["Commit"] --> B["Build and unit test"] --> S["Scan, SBOM, sign image"] --> P["Push image by digest"] --> U["Update config repo"] --> A["Argo CD syncs staging"] --> T["Smoke tests and SLO checks"] --> R["Progressive prod rollout<br/>5, 25, 100 percent"]
  R -->|"metrics bad"| RB["Automatic rollback"]
  R -->|"healthy"| DONE["Release complete"]
```

Build once → sign → promote same digest through envs; GitOps; Argo Rollouts: canary steps (1 %→5 %→25 %→100 %) with Prometheus analysis (error rate, latency SLO, business KPIs), auto-abort/rollback; feature flags for decoupled release; DB expand/contract; per-region waves; change tracking & annotations on dashboards; freeze policies; audit.

## D7. Design observability for 10k pods with cost control.
OTel Collector tiered (agent DaemonSet → gateway), metrics with cardinality budgets/recording rules, sampling (tail-based traces), log tiering (hot 7 d/warm 30 d/cold), exemplars linking metrics→traces, SLO-based alerts (burn rate) not cause alerts, Mimir/Thanos for long-term, per-team dashboards via Grafana folders/labels, cost attribution of telemetry, retention policies.

## D8. Design a GPU/AI training & inference platform on K8s.
Node pools by GPU type with taints, NVIDIA GPU Operator (drivers, device plugin, DCGM exporter), MIG/time-slicing for sharing, DRA for flexible allocation, Kueue/Volcano for gang scheduling & fair-share quotas, topology-aware placement (NVLink, RDMA/EFA, Multus/SR-IOV), checkpointing to object storage with spot GPUs, inference autoscaling with KEDA on queue/latency (+ scale-to-zero cautiously due to cold starts, model-loading time), model caching (PVC/nodes), observability (GPU util, memory, SM occupancy), cost controls.

---

[← Previous: 13.3 Scenario-based Q&A (production incidents), the core of Senior/Principal loops](../13_interview_prep/03_scenario_based_qanda_production_incidents_the.md) | [Index](../README.md) | [Next: 13.5 Principal-level "judgment" questions →](../13_interview_prep/05_principal_level_judgment_questions.md)
