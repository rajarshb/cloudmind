# 21 · IC6 Design Scenarios and Mock Interviews

> **Level:** IC5 → IC6
> **Goal:** Practise open-ended design and incident rounds. Each scenario shows how a strong answer is structured: clarify → quantify → design → failure modes → operations → trade-offs.

---

## How to answer any design question (framework)

1. **Clarify requirements:** workload, size, growth, latency/IOPS/BW, protocols, RPO/RTO, compliance, budget, team skills, existing estate.
2. **Quantify:** convert to numbers (TB, IOPS, MB/s, GB/day change, network bandwidth, rack kW).
3. **Propose architecture:** tiers, protocols, topology, sites; justify each choice against a requirement.
4. **Failure analysis:** disk → node → rack → site → human error → ransomware → software bug.
5. **Operations:** monitoring, upgrades, capacity, security, automation, runbooks.
6. **Trade-offs & alternatives:** cost vs risk, build vs buy, complexity.
7. **Rollout plan:** pilot, migration, validation, rollback.

Say your assumptions out loud. An IC6 answer is a *conversation about trade-offs*, not a product list.

---

## Scenario 1 · Tier-1 platform for 5,000 VMs + databases across two data centres

**Requirements:** 2 DCs 40 km apart, RPO 0 for tier-0 DBs, RPO 15 min others, 800 TB usable, mixed VM + Oracle + SQL, 300 K IOPS peak at 1 ms, VMware.

**Strong answer outline**
- **Tiering:** Tier-0 (≈150 TB) all-flash NVMe, sync-protected; Tier-1/2 all-flash (QLC capacity) async-protected; backups to separate immutable target.
- **Protection:** MetroCluster IP *or* SnapMirror Active Sync (for SAN LUN/VM granularity) for tier-0 with a **third-site mediator**; SnapMirror async for tier-1/2; vault + tamperproof snapshots.
- **Connectivity:** Dual FC fabrics (NVMe/FC where supported) for DBs; NFS (or FC) datastores for VMs; dedicated ISLs/DWDM, latency measured < 2 ms RTT.
- **Capacity maths:** 800 TB usable ×1.3 growth/yr, assumptions on 3:1 efficiency but plan with 2:1, headroom 25%.
- **Performance headroom:** each HA pair ≤ 50% CPU so one-node failure still meets SLO; QoS ceilings on dev/test.
- **Operations:** Active IQ, Harvest/Grafana, ANDU rolling upgrades, SnapCenter for apps, DR runbooks with quarterly drills.
- **Trade-offs:** Active Sync more flexible vs MetroCluster simpler “whole-site” operations; cost of sync latency for write-heavy apps.

**Follow-ups:** What if inter-site latency is 8 ms? (Use app-level replication/async; sync mirror will hurt commits.) What happens if the mediator site is unreachable *and* inter-site link breaks? (Which site stays up? defined by bias/preferred site, documented, tested.)

---

## Scenario 2 · Build a 20 PB scale-out file/object platform for AI training

**Requirements:** 2,000 GPUs, 500 GB/s aggregate read, 100 GB/s checkpoint write, 20 PB usable growing 40%/year, multi-tenant research teams.

**Outline**
- **Tiers:** NVMe flash **hot tier** (~2 PB) on parallel FS (WEKA/Lustre/GPFS/VAST) + **object cold tier** (StorageGRID/S3, 18 PB) with automated policies; datasets pre-staged from object to flash.
- **Network:** separate storage fabric, 400 GbE/NDR per node, non-blocking leaf–spine, RoCE/IB tuning, GDS-capable topology.
- **Throughput maths:** 500 GB/s ÷ (≈ 25 GB/s per storage node) ⇒ ≥ 20 nodes + 30% headroom ⇒ 26–30 nodes; EC with rack failure domain; rebuild bandwidth reserved.
- **Checkpoints:** asynchronous multi-level (local NVMe → PFS → object), retention (keep last N + milestones), lifecycle to cold.
- **Multi-tenancy:** per-tenant quotas, QoS, namespaces/projects, auditing, data governance.
- **Failure modes:** metadata hot spots, straggler nodes, PFC storms, rebuild causing training stalls → mClock/QoS for rebuild.
- **Ops:** MLPerf Storage/elbencho acceptance tests, GPU utilisation dashboards, capacity runway (40%/yr growth ⇒ order lead time 6 months).

---

## Scenario 3 · Migrate 2 PB NAS from legacy filers to ONTAP with minimal downtime

**Requirements:** 800 NFS exports + 300 SMB shares, 4 hrs/month maintenance window, no data loss, 3 months.

**Outline**
- **Discovery:** inventory clients, permissions, ACLs, quotas, snapshot schedules, replication, dependencies (hard-coded mount paths).
- **Method options:** *XCP* (NetApp migration tool) for NFS/SMB, rsync/robocopy with security preservation, vendor-native (SnapMirror for NetApp-to-NetApp), storage virtualisation (FlexCache write-back/**FlexCache** as migration aid), or in-place `volume move` for ONTAP-to-ONTAP.
- **Plan:** baseline copy (online) → incremental syncs → **cutover rehearsal** → final sync during window → switch DNS/mounts/LIFs → validate permissions (ACL diffs) → keep old read-only for 2–4 weeks → decommission.
- **Risks:** SID/UID mapping, long paths, open files/locks, symlinks, sparse files, special files, performance impact on source, bandwidth, checksums verifying (e.g. XCP `verify`).
- **Communication:** wave plan by application owner, rollback criteria, go/no-go checklist.

---

## Scenario 4 · "Our storage is out of capacity in 5 weeks"

1. **Triage (day 0–1):** Verify numbers, find growth drivers (top consumers/tenants), check snapshots/clones/orphans, thin overcommit risk.
2. **Quick wins (week 1):** delete expired test data, expire snapshots with owner approval, enable/verify efficiency, tier cold data (FabricPool/S3), apply quotas, stop new onboarding.
3. **Medium (weeks 2–5):** emergency purchase (expedited), move data to cloud/other cluster, temporary capacity via cloud ONTAP/object.
4. **Prevention:** forecasting with lead time, chargeback, alert at 80% / 12-week runway, lifecycle policies.
5. **Communicate:** daily status; stakeholders; business impact of freeze on new projects.

---

## Scenario 5 · Ransomware recovery for 400 TB of file data

**Questions the interviewer will probe**
- Detection (ARP/entropy alerts) and **containment** (isolate affected clients/SVM LIF, disable shares, stop SnapMirror from replicating encrypted changes).
- **Which snapshot is clean?** Use snapshot diffs, entropy/AV scan on clone of snapshot (FlexClone, no impact), file activity audit.
- **Restore strategy:** volume `snapshot restore` (fast, rolls back everything) vs `restore-file` vs clone-and-copy-back (selective). Time estimates: SnapRestore is near-instant; copy-based restore of 400 TB at 20 GB/s ≈ 5.5 hours; at 2 GB/s ≈ 2.3 days (state the arithmetic).
- **Ensuring the attacker can't delete snapshots:** tamperproof snapshots, MAV, credentials rotation, separate vault.
- **Post-incident:** root cause (initial access), hardening, tabletop schedule, reporting/compliance.

---

## Scenario 6 · Design the storage for a multi-tenant Kubernetes platform (3 clusters, 1,500 namespaces)

- **Storage classes:** `gold-nvme-block` (RWO via NVMe/TCP or iSCSI), `silver-nas` (RWX NFS FlexGroup), `bronze-object` (S3 buckets via COSI/operators).
- **Isolation:** per-tenant SVM or per-tenant qtree + export policies, quotas, QoS policy groups; encryption (NVE) with per-tenant keys.
- **Data protection:** snapshots via CSI `VolumeSnapshot`, Trident protect/Velero for app-consistent backups, SnapMirror cross-cluster DR with namespace mapping.
- **Operational:** automated onboarding via GitOps, PVC expansion, monitoring PVC usage, orphan PV cleanup, upgrade matrix (CSI driver vs ONTAP vs K8s), node multipath configuration.
- **Failure modes:** CSI node plugin crash, stale iSCSI sessions, rapid PVC churn exhausting volume count/limits (ONTAP max volumes per node), snapshot storms.

---

## Scenario 7 · Mock interview transcript: Latency incident (excerpt)

**Interviewer:** Orders database p99 write latency jumped from 1 ms to 35 ms ten minutes ago. Go.

**Candidate:** First, I'd confirm scope and impact: is it one database or many, which LUNs/volumes, and did it start abruptly? Has anything changed in the last hour — deployments, snapshots, replication, firmware, network? I'd also check whether failover or rebuild is active. [*clarify, scope*]

**Interviewer:** Only this DB cluster. No known changes. Other tenants fine.

**Candidate:** That points to either the paths used by this host group or a workload effect on their volumes. I'd compare host-side `await` and queue depth per path with array-side volume latency broken down by component. If array internal latency is small while host sees 35 ms, I'd look at the fabric: error counters, slow-drain on the switch ports, and multipath path states. If array-side latency is high, I'd check whether the latency is in disk, CPU, NVRAM/CP or QoS. [*partition the path*]

**Interviewer:** Array shows write latency in the "NVRAM" and "disk" components.

**Candidate:** That suggests writes are queuing at consistency-point flush: possible back-to-back CPs. I'd check aggregate fullness, SSD health (garbage collection, a failing drive), any rebuild/scrub, and whether another workload started a write burst such as a restore or a clone/copy that shares the aggregate. If I find a noisy neighbour, mitigation is a QoS max on it right now; if it's a degraded drive, a proactive disk copy or replacement. After stabilising, I'd add alerts on CP type and aggregate free space and a QoS guardrail for batch jobs. [*mitigate, root-cause, prevent*]

**What made this strong:** hypothesis ranking, specific counters, mitigation before root cause, prevention at the end.

---

## Scenario 8 · Trade-off drills (answer in 60 seconds each)

1. All-flash vs hybrid for a 2 PB file share with 5% hot data?
2. FC vs NVMe/TCP for a brand-new virtualised cluster in 2026?
3. SnapMirror Sync vs application-level replication for a PostgreSQL primary?
4. One big cluster vs many smaller clusters (cells)? (Blast radius vs operational overhead.)
5. Erasure coding 8+3 across 3 racks — what's wrong? (Need ≥ 11 failure domains or EC layout allowing multiple chunks per rack but tolerating a rack loss: e.g. k+m chunks distributed so no rack holds more than m chunks.)
6. Using cloud object storage as primary NAS tier via FabricPool — risks?
7. Buying 100% of storage from one vendor vs multi-vendor?

## Key takeaways

- Structure beats memorisation: **clarify → quantify → design → fail → operate → trade off**.
- Always include **numbers** (bandwidth, rebuild time, restore time, headroom) and **failure modes**.
- Show how you'd **operate and evolve** the system, not just launch it.
