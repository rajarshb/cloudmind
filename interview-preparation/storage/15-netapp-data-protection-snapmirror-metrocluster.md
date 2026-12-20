# 15 · NetApp Data Protection: SnapMirror, SnapVault, MetroCluster, SnapLock

> **Level:** Advanced → IC6
> **Goal:** Understand each replication/backup technology, how to configure and operate it, and how to choose between them.

---

## 0. Start from zero: how SnapMirror, MetroCluster and friends protect data

Chapters 11 and 12 gave you the ideas (snapshots, replication, RPO/RTO, quorum). This section shows how NetApp turns them into products, in the order you'd learn them.

### 0.1 SnapMirror: replication built on snapshots

**The goal:** keep a copy of a volume on another cluster (another room, another city), updated regularly, with minimal network traffic.

**How it works, with a worked example.** Source volume `vol1` at the primary site; destination `vol1_dr` at the DR site.

```
Monday 00:00  ① Create snapshot S1 on source.
              ② BASELINE: send ALL blocks referenced by S1 to the destination.
              Destination now has a full copy plus snapshot S1.

Monday 01:00  ③ Create snapshot S2 on source.
              ④ Ask: "what changed between S1 and S2?" (WAFL knows from its block maps;
                 no scanning of files needed).  Suppose 5 GB changed.
              ⑤ Send ONLY those 5 GB (and they're sent in reduced form).
              Destination now equals S2.   (S1 is the "common snapshot" both sides share.)

Tuesday ...   Repeat forever: tiny incremental updates.
```
Key vocabulary:
- **Common snapshot:** the last snapshot both sides have. SnapMirror needs it as the starting reference. If it is deleted, you must re-baseline (a full copy again), so never delete snapshots SnapMirror is using.
- **Lag time:** how old the newest snapshot on the destination is. **That is your real RPO.** If updates run hourly but an update failed, the lag grows, so alert on it.
- The destination volume is **read-only** (type DP) until you *break* the relationship.

**Three flavours:**
| Policy | Meaning | Use |
|---|---|---|
| **Mirror** (MirrorAllSnapshots) | Destination mirrors source, including all its snapshots | Disaster recovery |
| **Vault** | Destination keeps its *own* longer retention, chosen by snapshot label (e.g. keep 12 monthly) | Backup |
| **Unified (MirrorAndVault)** | Both in one relationship | DR + backup together |

### 0.2 Failover and failback in SnapMirror terms

```
Disaster at primary:
  snapmirror break    → destination volume becomes read-write ("promoted")
  mount / map it at the DR site → applications start there

After primary is repaired:
  snapmirror resync (in the REVERSE direction) → send only the changes made at DR back to primary
  planned cutover back, then resync again in the original direction
```
Danger: running `resync` in the wrong direction overwrites the good side. Always check `snapmirror show` for source/destination before pressing Enter.

### 0.3 SnapMirror Synchronous and Active Sync (zero RPO)

Normal SnapMirror is asynchronous: RPO = lag. For **zero data loss**:
- **SnapMirror Synchronous:** each write is committed to both sites before acknowledgement (chapter 12, section 0.5).
- **SnapMirror Active Sync:** goes further, both copies are *live* (read/write paths at both sites) for SAN LUNs; a **Mediator** (the tie-breaker/witness) at a third place arbitrates split-brain. If the primary dies, hosts keep using the other copy with **almost no interruption** (automatic failover). Chosen per application (VMware datastore, Oracle).

### 0.4 MetroCluster: a whole site mirrored at the hardware level

SnapMirror protects *volumes*. **MetroCluster** protects the *entire cluster*: two clusters in two sites (up to hundreds of kilometres apart) joined so that **every write goes to both sites before acknowledgement** and all configuration is mirrored.

How, in three ideas:
1. **SyncMirror:** each aggregate has two copies called **plexes**: plex0 on local disks and plex1 on disks at the other site, kept identical.
2. **NVRAM mirroring across sites:** the write log is copied to the DR partner node at the other site, not just the local HA partner. So each node has a local HA partner *and* a remote DR partner.
3. **Mirrored SVM configuration:** each site holds a stopped "shadow" copy of the other site's SVMs.

```
Site A  ◄────── fibre/IP links (sync) ──────►  Site B
 A's data (plex0)  mirrors → plex1 at B         B's data (plex0) mirrors → plex1 at A
 SVM_A (running)    shadow of SVM_B (stopped)   SVM_B (running)  shadow of SVM_A (stopped)
                         Mediator / tiebreaker at a 3rd site
```
**Switchover:** if site A is lost, site B starts the shadow SVM_A using plex1 data. **RPO = 0**; clients reconnect to the same addresses. Planned switchover (for maintenance) is graceful and non-disruptive. After repair you **heal** (resync plexes) and **switch back**. MetroCluster needs reliable links and must avoid split-brain (hence the third-site mediator).

**SnapMirror async vs Active Sync vs MetroCluster, in one line each:** async = cheapest, loses minutes; Active Sync = zero RPO for chosen SAN apps, flexible; MetroCluster = zero RPO for *everything*, rigid, dedicated hardware.

### 0.5 SnapLock, tamperproof snapshots and ransomware

- **SnapLock (WORM = Write Once Read Many):** files can be written once and then *cannot be modified or deleted until a retention date*, even by administrators (Compliance mode). Uses a secure internal clock so changing the system date doesn't help. For legal/regulatory retention.
- **Tamperproof snapshots:** lock chosen snapshots against deletion until an expiry time.
- **Multi-admin verification:** deleting a volume or snapshot requires a *second* administrator's approval.
- **Autonomous Ransomware Protection (ARP):** learns what normal activity looks like per volume and raises an alert (and takes a snapshot) when it sees mass encryption patterns (sudden high-entropy writes, many files changing extension).

**Putting it together (ransomware-resilient design):** frequent local snapshots (fast recovery) + SnapMirror vault to a separate cluster with different credentials + locked snapshots there + MAV + ARP + a tested restore plan.

### 0.6 Which tool for which need

| Need | Tool |
|---|---|
| "I deleted a file" | Local snapshot (client self-service) |
| Backup with longer history elsewhere | SnapMirror vault |
| DR, loss of a few minutes OK | SnapMirror async |
| Zero loss, selected SAN apps | SnapMirror Active Sync |
| Zero loss, whole site, NAS and SAN | MetroCluster |
| Legal retention | SnapLock |
| Ransomware | ARP + locked snapshots + vault + MAV |

---

## 1. SnapMirror fundamentals (reference section)


![SnapMirror incremental replication](assets/07-snapmirror-incremental.svg)

SnapMirror replicates **snapshots** block-by-block from a source volume/SVM to a destination:

1. **Baseline:** create snapshot → transfer all blocks.
2. **Incremental updates:** new snapshot → send only the **changed blocks** since the common snapshot (block-level diff via WAFL snapmaps – no scanning).
3. Destination volume is **read-only (DP)** until broken/promoted.
4. **Storage efficiency is preserved** (dedupe/compression/compaction) over the wire where possible, reducing WAN usage.

### 1.1 Relationship types and policies

| Type | Policy | Meaning |
|---|---|---|
| **XDP (default)** | `MirrorAllSnapshots` | DR: replicate all source snapshots; destination mirror matches source |
| XDP | `MirrorLatest` | DR: only latest snapshot |
| XDP | **`XDPDefault` / `Vault`** | Backup: replicate selected snapshots (by label) with own retention on destination |
| XDP | `MirrorAndVault` ("unified replication") | Both DR and backup in one relationship |
| **Sync** | `Sync` (strict) / `StrictSync` | Zero RPO (strict: fail source writes if mirror can't keep up; relaxed: fall out of sync to async) |
| **SnapMirror Active Sync** | `AutomatedFailOver` / `AutomatedFailOverDuplex` | Zero RPO + transparent failover with Mediator |
| **SVM DR** | `-identity-preserve true/false` | Replicates the whole SVM (volumes + config, LIFs optional) |
| **SnapMirror Cloud** | to S3 targets | Object-backed backup (`snapmirror ... -policy` to cloud endpoint) |
| **Consistency Group (CG) SnapMirror** | `-consistency-group` | Atomic multi-volume replication |

### 1.2 Setup runbook (async DR volume)

```
# 1) Intercluster networking on both clusters
network interface create -vserver cluster1 -lif ic1 -service-policy default-intercluster -home-node node1 -home-port e0c -address 10.50.1.11 -netmask 255.255.255.0
# 2) Peer clusters (authentication passphrase)
cluster peer create -peer-addrs 10.60.1.11,10.60.1.12 -generate-passphrase        # source side; then on dest:
cluster peer create -peer-addrs 10.50.1.11,10.50.1.12                              # enter passphrase
cluster peer show ; cluster peer health show
# 3) Peer SVMs
vserver peer create -vserver svm1 -peer-vserver svm_dr -applications snapmirror -peer-cluster clusterB
vserver peer accept -vserver svm_dr -peer-vserver svm1                             # on the destination
# 4) Destination volume (type DP) – or let snapmirror create it
volume create -vserver svm_dr -volume vol1_dr -aggregate aggrB1 -size 1TB -type DP
# 5) Create & initialise
snapmirror create -source-path svm1:vol1 -destination-path svm_dr:vol1_dr -policy MirrorAllSnapshots -schedule hourly
snapmirror initialize -destination-path svm_dr:vol1_dr
snapmirror show -destination-path svm_dr:vol1_dr -fields state,status,lag-time,total-progress
```
Security options: **cluster peer encryption (TLS)** for data in flight is on by default in modern releases.

### 1.3 DR operations

| Goal | Commands (on destination) |
|---|---|
| **Test failover w/o disturbing replication** | `volume clone create` from the latest snapshot (FlexClone) on destination → map LUNs/mount NFS from clone |
| **Planned failover** | Quiesce app → `snapmirror update` → `snapmirror quiesce` → `snapmirror break` → map/export dest → cutover clients |
| **Unplanned failover** | `snapmirror break` (RPO = lag at failure) → bring up services |
| **Reverse/resync (failback)** | `snapmirror resync -source-path svm_dr:vol1_dr -destination-path svm1:vol1` (reverse) → update → break → resync original direction |
| **Reverse and flip** | `snapmirror resync` after break to make dest the new source |
| **Delete** | `snapmirror delete` then `snapmirror release` on source (removes snapshot holds) |

Check: `snapmirror show -fields state,status,healthy,lag-time,unhealthy-reason`.
**Lag-time** = now − timestamp of last successfully transferred snapshot (this is your actual RPO).

### 1.4 Common SnapMirror problems

| Symptom | Likely cause |
|---|---|
| `Transfer failed: ... destination volume is not big enough / out of space` | Destination capacity, dedupe/snapshot growth; volume autosize |
| Lag growing | WAN bandwidth, large change rate, transfers overlapping the schedule, throttle set, source busy |
| `No common snapshot` | Common snapshot deleted/expired → rebaseline needed; avoid deleting snapshots with `snapmirror` holds |
| Peering unhealthy | Intercluster LIF/MTU/firewall (ports 11104/11105), certificate/time sync |
| "Quiesced/Broken-off" unexpectedly | Manual break/DR test left in that state |
| Destination volume is online RW after failover | Failback needs `resync`, which discards destination-only changes after the common snapshot |

Tuning: `snapmirror policy modify -throttle`, QoS on SnapMirror, `snapmirror modify -throttle`, multiple parallel transfers (limit per node), schedule staggering, intercluster LIF per node, dedicated intercluster ports.

## 2. SnapVault / vault policy (backup)

- Destination keeps **its own retention** independent of source (e.g. source 7 daily; vault 12 monthly + 7 yearly).
- Snapshots are chosen by **label** (e.g. `daily`, `weekly`, `monthly`) defined in the source snapshot policy and matched in the vault policy rule.
```
snapmirror policy create -vserver svm_dr -policy vault_gfs -type vault
snapmirror policy add-rule -vserver svm_dr -policy vault_gfs -snapmirror-label weekly -keep 12
snapmirror policy add-rule -vserver svm_dr -policy vault_gfs -snapmirror-label monthly -keep 24
```
- Restore from vault: `snapmirror restore` (to source/new volume) or **FlexClone** from a vault snapshot.

## 3. Tamperproof, WORM and ransomware features

- **SnapLock Compliance / Enterprise:** WORM (Write Once Read Many) volumes with retention periods tied to a **ComplianceClock**; Compliance = even admins can't delete; Enterprise = privileged-delete allowed with audit. Used for SEC 17a-4, FINRA, healthcare retention.
- **Snapshot locking (tamperproof snapshots)** on non-SnapLock volumes: `volume snapshot modify -snaplock-expiry-time`. Requires compliance clock initialised.
- **Multi-admin verify (MAV):** protects commands like `volume delete`, `snapshot delete`, `cluster peer delete` by requiring approval from another admin group.
- **ARP (Autonomous Ransomware Protection)**, **ARP/AI** (newer releases) – learns workload, detects entropy, sudden extension changes, high file-activity; automatically creates snapshots.
- **Isolated recovery environment:** replicate to an air-gapped/vault cluster with locked snapshots, scheduled connectivity.

## 4. MetroCluster

**Purpose:** transparent, **zero-RPO** disaster recovery across two sites ≤ ~300 km (IP: up to ~700 km with limits; verify the latest docs) by **mirroring aggregates** (SyncMirror) and **NVRAM** between two clusters configured as one stretched system.

### 4.1 Architecture

![MetroCluster architecture](assets/08-metrocluster.svg)
```
Site A (Cluster A)                         Site B (Cluster B)
  HA pair A1⇄A2 ── plex0 (local pool)        HA pair B1⇄B2 ── plex0 (local pool)
        └── plex1 (mirror of B's data)  ⇄    └── plex1 (mirror of A's data)
  NVRAM mirrored to DR partner (A1↔B1, A2↔B2) over inter-site link
  Back-end: FC-VI (FC MetroCluster) or IP (MetroCluster IP uses dedicated Ethernet ISLs)
  Tiebreaker / Mediator at 3rd site (monitors, can't force switchover automatically unless Tiebreaker+ONTAP Mediator based automatic unplanned switchover - AUSO)
```
- **Configurations:** **MetroCluster FC** (bridges FC-to-SAS, FC-VI cards, dedicated fibre), **MetroCluster IP** (Ethernet back-end, simpler, supports AFF/FAS, 4-node or 8-node).
- Each node has a **DR partner** at the other site; each HA pair also has a local partner (so you survive both single-node *and* site failures).
- **SVM-level:** each site's SVMs have mirrored "sync-source" ↔ "sync-destination" SVMs (the destination SVM is stopped; on switchover it starts).

### 4.2 Operations
```
metrocluster show                                   # configuration state, mode
metrocluster check run ; metrocluster check show    # pre-switchover checks
metrocluster node show ; metrocluster configuration-settings show-status
metrocluster switchover                              # planned (negotiated) ; add -forced-on-disaster true for unplanned
metrocluster heal -phase aggregates ; heal -phase root-aggregates   # re-sync plexes after site returns
metrocluster switchback                              # return to normal
```
- **Switchover** (planned): maintenance without data loss. **Unplanned (forced) switchover** at disaster: the surviving site takes ownership of the failed site's SVMs/data (RPO 0 because the mirror is synchronous).
- **Healing** → **switchback**: the recovered site's aggregates must resync (plex resync time depends on changed data) before you switch back.
- Do **not** run unplanned switchover if the other site is *actually alive* but isolated (split-brain risk) → Tiebreaker/Mediator and procedures.

### 4.3 MetroCluster vs SnapMirror Active Sync

| | MetroCluster | SnapMirror Active Sync |
|---|---|---|
| Scope | Entire cluster/site (all data) | Per-volume/CG (selected LUNs / VMs) |
| Protocols | NAS + SAN | **SAN (FC/iSCSI/NVMe)**; NAS in newer versions limited |
| Topology | Two clusters stretched as one config | Two independent clusters peered |
| Flexibility | Rigid, hardware/ISL dependent | Flexible, cheaper, can mix models |
| Typical use | Whole-datacenter zero-RPO | Tier-0/1 app protection (Oracle, VMware, SQL) |

## 5. Choosing a protection scheme (decision table)

| Requirement | Pick |
|---|---|
| Operational "oops" recovery within hours | Local snapshots (+ client self-service) |
| Offsite backup with long retention | SnapMirror **vault** (+ SnapLock/lock snapshots) |
| DR with RPO minutes, any distance | SnapMirror async (MirrorAllSnapshots) |
| DR for an entire SVM (config + data) | SVM DR |
| RPO 0 for a few critical apps, SAN | SnapMirror Active Sync |
| RPO 0 for whole site, NAS+SAN | MetroCluster |
| Cloud DR | SnapMirror to CVO / FSx ONTAP / BlueXP DR |
| Compliance WORM | SnapLock |
| Ransomware | ARP + tamperproof snapshots + isolated vault + MAV |

## 6. Application-consistent protection: SnapCenter & plugins
**SnapCenter** orchestrates app-consistent snapshots, clones and restores (Oracle, SQL Server, SAP HANA, Exchange, VMware via SCV, file systems), then triggers SnapMirror/SnapVault updates. Alternatives: Trident protect for Kubernetes, BlueXP backup & recovery, 3rd-party (Veeam, Commvault) leveraging snapshots.

## 7. Interview Q&A chain

1. **"How does SnapMirror achieve incremental transfers so efficiently?"** → Snapshot diff via WAFL block maps; common snapshot; no file walk.
2. **"What does lag time represent and how do you alert on it?"** → Real RPO; alert at e.g. 2× schedule; track trending/failed transfers.
3. **"We failed over to DR. How do we fail back?"** → Reverse resync, delta replication, planned cutover, verify, restore original relationship; test periodically.
4. **"MetroCluster vs SnapMirror Sync vs Active Sync?"** → Scope, topology, failure behaviour, mediator, cost.
5. **"A WAN link is unreliable; SnapMirror is falling behind. Options?"** → Throttle/QoS, compress-in-flight/efficiency, schedule, dedicated intercluster ports/MTU, increase bandwidth, reduce churn, tiered RPO, seeding via transport/cloud (SnapMirror Cloud).
6. **"How would you protect against admin credential theft?"** → MAV, tamperproof snapshots, separate vault cluster/security domain, RBAC/MFA, immutable offline copy.

## Key takeaways

- SnapMirror = snapshot-based, block-level incremental; policy decides DR vs vault vs unified; **lag-time = real RPO**.
- MetroCluster = site-level SyncMirror + NVRAM mirror, zero RPO, with mediator/tiebreaker to avoid split-brain; Active Sync is the lighter SAN alternative.
- Combine **replication (availability)** with **immutable snapshots/vault (recoverability)**.
