# 12 · High Availability, Replication and Disaster Recovery

> **Level:** Intermediate → IC6
> **Goal:** Design for availability and recovery using RPO/RTO, replication modes, quorum, split-brain avoidance and tested runbooks.

---

## 0. Start from zero: surviving failures, from a single disk to a whole city

### 0.1 Three different questions

When people say "make it highly available" they are mixing up three separate questions:

| Question | Name | Time to recover | Typical protection |
|---|---|---|---|
| A **component** died (disk, controller, cable) | **High availability (HA)** | Seconds, automatic | RAID, dual controllers, multipath |
| A whole **site** is gone (fire, flood, power) | **Disaster recovery (DR)** | Minutes to hours, often decided by a human | A second site with a copy of the data |
| Someone **deleted or corrupted** the data (mistake, bug, ransomware) | **Backup / point-in-time recovery** | Minutes to days | Snapshots, backups, immutable copies |

A common and expensive mistake: using one tool (e.g. replication) for the wrong problem. Replication copies a deleted file to the second site within seconds, so it solves DR but *not* accidents.

### 0.2 Two numbers every design starts from

- **RPO (Recovery Point Objective): how much data may we lose?** Measured as time before the failure. RPO = 15 min → the recovered copy may be missing the last 15 minutes of writes.
- **RTO (Recovery Time Objective): how long may we be down?** RTO = 1 hour → services must be back within an hour.

Business people decide these by asking "what does an hour of downtime / lost orders cost?". Engineers then choose the cheapest design that meets them. Lower numbers cost exponentially more: RPO 0 / RTO 0 means two live copies, fast links and complex software.

### 0.3 Availability, in "nines"

| Availability | Allowed downtime per year |
|---|---|
| 99% | 3.65 days |
| 99.9% ("three nines") | 8.8 hours |
| 99.99% | 52.6 minutes |
| 99.999% | 5.3 minutes |

Components in a *chain* multiply availability (two 99.9% parts in series = 99.8%); components in *parallel* (redundancy) improve it: two 99% systems in parallel give `1 − (0.01 × 0.01) = 99.99%`. This is why redundancy works and why every single point of failure is the enemy.

### 0.4 HA inside one site, step by step (dual-controller array)

![HA takeover](assets/24-ha-takeover.svg)

A typical array has two controllers sharing the disks. Each controller owns some volumes and mirrors its in-flight writes to the other's memory. If controller A dies:

```
1. B notices A's heartbeat stopped.
2. B "takes over": claims A's disks/volumes, replays A's mirrored write log (so no acknowledged write is lost).
3. B takes over A's network addresses; servers' multipath switches to B's ports.
4. Servers see a brief pause (seconds). Nothing else.
5. When A is repaired, "giveback" returns its work.
```
Cost: after failover one controller does the work of two, so each controller should run below ~50% load or performance tanks in an incident. (This single rule explains many outages.)

### 0.5 Replication: keeping a copy at another place

![Sync vs async](assets/22-sync-vs-async.svg)

Two main flavours, and understanding the difference is crucial:

**Synchronous replication:** the application is told "write complete" **only after both sites have stored it.**
```
App ──write──► Site A disk ──copy──► Site B disk
                 ▲                      │
                 └────── ack ◄──────────┘     then App gets "done"
```
- **RPO = 0** (no acknowledged data is ever lost).
- Every write waits for a round trip to site B. Light in fibre travels ~5 µs per km each way, so 100 km adds ~1 ms (2 × 100 × 5 µs) to **every** write. Beyond ~100-300 km that becomes painful, so sync is for metro distances.

**Asynchronous replication:** write completes at site A immediately; a background process ships changes to site B later (e.g. every few minutes, using snapshot differences).
- **RPO = the lag** (seconds to hours): if site A dies, you lose whatever hadn't been shipped.
- No latency penalty; works at any distance over modest WAN links.

**Worked bandwidth example (async):** 2 TB changes per day; after compression/dedupe 40% remains = 0.8 TB. Over 8 hours: 0.8 × 10¹² B ÷ 28,800 s ≈ 28 MB/s ≈ 222 Mb/s. Provision ~400 Mb/s to leave headroom for bursts and catching up after an outage.

### 0.6 The scariest failure: split-brain

![Quorum and split-brain](assets/23-quorum-split-brain.svg)

Suppose sites A and B both hold writable copies and the link between them is cut. Each site *cannot tell* whether the other site died or just the cable did. If both decide "I'm in charge" and accept writes, the two copies **diverge** and you can't merge them: **split-brain** (data corruption of the worst kind).

**The cure is a vote.** Add a **third party**, a tie-breaker ("witness", "mediator", "quorum device"), preferably in a third location. A site may continue only if it can reach **a majority** (2 of 3) of voters.

```
          Site A ──── link cut ──── Site B
             \                       /
              \──────  Witness ─────/
Scenario: link A-B is cut but both can see the witness → witness says "A keeps running, B must stop."
Scenario: A is isolated from everything → A (minority of 1) STOPS itself; B + witness (majority of 2) carry on.
```
Principle: *when in doubt, a site stops serving* (sacrificing availability to keep data consistent). This "majority" logic recurs in Ceph MONs, etcd, NetApp's cluster quorum and mediators.

### 0.7 Failover and failback: the two halves of DR

1. **Detect** the disaster.
2. **Fence** the old primary (make sure it cannot write).
3. **Promote** the copy at site B to read-write.
4. **Redirect** users (DNS, IP, network paths).
5. **Validate** the application.
6. Later: **fail back**: reverse the replication to bring the repaired site up to date, then switch back in a planned window.

Failback is where DR plans fail most often, because nobody rehearsed it. **A DR plan that has never been tested is a hope, not a plan.**

### 0.8 Test types, easiest to hardest

Tabletop (talk through) → test one component → **clone the DR copy and boot it, without stopping replication** → planned full failover → surprise exercise.

### 0.9 Cheat sheet

| Need | Technique |
|---|---|
| Survive a disk | RAID, EC |
| Survive a controller | HA pair |
| Survive a rack/room | Spread copies across racks, mirrored shelves |
| Survive a site with **zero** data loss | Sync replication (metro) + witness |
| Survive a site, minutes of loss OK | Async replication |
| Survive "oops"/ransomware | Snapshots + immutable backup |

---

## 1. Definitions (reference section)


| Term | Meaning |
|---|---|
| **HA** | Survive component/node failure **within a site**, automatically, seconds–minutes |
| **DR** | Recover from a **site/region** failure, often with an explicit decision |
| **BC (Business continuity)** | People + process + tech |
| **RPO** | Max tolerable data loss (time) |
| **RTO** | Max tolerable downtime |
| **RTA/RPA** | *Actual* values measured in drills |
| **Availability** | `uptime/(uptime+downtime)`; 99.9% ≈ 8.8 h/yr, 99.99% ≈ 52.6 min/yr, 99.999% ≈ 5.3 min/yr |

Availability of serial components multiplies; parallel redundancy improves it:
`A_serial = A1 × A2`, `A_parallel = 1 − (1−A1)(1−A2)`.

## 2. Replication modes

| Mode | Behaviour | RPO | Latency impact | Distance |
|---|---|---|---|---|
| **Synchronous** | Write acknowledged to host only after **both** sites persist it | ~0 | + RTT every write (~1 ms per 100 km) | ≤ ~100–300 km (metro) |
| **Asynchronous** | Ack after local write; replicate later (snapshot-diff or journal) | seconds–hours | None | Unlimited |
| **Semi-sync / near-sync** | Async with tight lag target; falls back to async if the link is slow | ~seconds | Minimal | Any |
| **Active/Active (stretched)** | Both sites serve I/O for same dataset, witness decides | 0 | Sync RTT | Metro |

**Consistency:** replicate **consistency groups** (all volumes of an app) so the DR copy is write-order consistent.

### Replication layers
- **Array-based** (SnapMirror, SRDF, TrueCopy, HUR): offloaded, storage-aware.
- **Host/volume-based** (DRBD, Veritas VVR, LVM mirror).
- **Hypervisor-based** (vSphere Replication, Zerto, SRM).
- **Application-based** (Oracle Data Guard, SQL Always On, PostgreSQL streaming replication) – app aware, often best RPO/RTO.
- **Object replication** (S3 CRR, StorageGRID).

## 3. Split-brain, quorum and witnesses

If the link between two sites breaks, each site may think the other is dead and both take over → **split-brain** (two writable copies, diverging data).
- Prevent with **quorum/tie-breaker (third site/mediator)**, **fencing (STONITH/SCSI-3 PR)** and clear **site-preference** rules.
- ONTAP: **MetroCluster Tiebreaker** (or ONTAP Mediator for MetroCluster IP & SnapMirror Active Sync) – a *third site* observer.
- Odd numbers of voters (3 or 5), independent failure domains for each, tested network paths.
- **Fail-safe rule:** if an isolated site can't reach quorum, it **stops serving** (trade availability for consistency).

## 4. Failover and failback

1. **Detect** (monitoring + human decision for DR; automatic for local HA).
2. **Fence** the old primary (ensure it can't write).
3. **Promote** the secondary (break replication relationship, make it read-write).
4. **Redirect clients** (DNS TTL, LIF/VIP, load balancer, SAN rezoning, VMware SRM re-IP).
5. **Validate** application and data.
6. **Failback:** reverse-resync (replicate delta back), planned cutover during a window; *do not skip testing it*—failback is where most DR plans fail.

**DR test types:** tabletop → component → **non-disruptive clone test** at DR (FlexClone of the mirror, no impact on replication) → **planned full failover** → unannounced game-day.

## 5. NetApp HA/DR portfolio (overview; details in chapter 15)

| Feature | Scope | RPO | Notes |
|---|---|---|---|
| **HA pair + Storage failover (SFO)** | Local node failure | 0 | Partner takes over aggregates via takeover; NVRAM mirrored |
| **SyncMirror** | Mirrors aggregate plexes (local or site) | 0 | Basis of MetroCluster |
| **MetroCluster (FC/IP)** | Metro-distance **zero-RPO/near-zero RTO** cluster-level | 0 | Switchover (planned/unplanned) of entire site |
| **SnapMirror (async)** | Volume/SVM/CG level, snapshot-based | minutes–hours | Efficient (block-level incremental, preserves dedupe) |
| **SnapMirror Synchronous (SM-S)** | Volume level, sync | 0 | Strict or relaxed sync policy |
| **SnapMirror Active Sync (SMAS, formerly SM-BC)** | **Active/active LUN access** across 2 clusters for SAN (VMware, Oracle) | 0, RTO ≈ 0 | Needs Mediator |
| **SnapMirror to cloud / FabricPool mirror** | Hybrid | varies | BlueXP |
| **SnapVault / vault policy** | Backup retention | per schedule | Different (longer) retention on secondary |
| **SVM DR** | Replicates SVM config (identity-preserve) | per schedule | Entire tenant |

## 6. HA design patterns for storage consumers

- **Stateless frontends + replicated data tier** (app-level replication beats storage-level when possible).
- **Multi-AZ/multi-site** with quorum clusters (etcd, Kafka, Ceph MONs: 3 or 5 members across ≥ 3 failure domains).
- **Dual-write/queue-based** designs for event data.
- **Graceful degradation**: read-only mode, cached reads.

## 7. Calculating bandwidth for async replication

```
Required WAN bandwidth ≥ (daily changed data after dedupe/compression) / (replication window) × safety factor
```
Example: 2 TB/day change, 70% reducible → 0.6 TB/day over the WAN. If the replication window is 6 h: 0.6 TB / 21,600 s = ~28 MB/s ≈ 222 Mb/s → provision ≥ 400 Mb/s with headroom. Include **initial baseline** transfer (ship disks/“seeding” or throttle) and **resync after outage** (burst).

## 8. Failure scenarios you must reason about

| Failure | Local HA | Async DR | Sync/MetroCluster |
|---|---|---|---|
| Disk | RAID rebuild | – | – |
| Controller | SFO takeover | – | – |
| Shelf/stack | Aggregate may go offline unless mirrored (SyncMirror) | – | Plex survives |
| Switch/fabric | Multipath | – | Redundant ISLs |
| Site loss | ✗ | Promote at DR (RPO = lag) | Automatic/ managed switchover (RPO 0) |
| Logical corruption/deletion | ✗ replicates instantly | Delayed copy / vault | ✗ replicates; need snapshots/backup |
| Ransomware | ✗ | Copies may be encrypted too | Use immutable vault |

> **Key insight:** *Replication copies mistakes as faithfully as good data.* HA/DR does not replace backups/snapshots/immutability.

## 9. Interview Q&A chain

1. **"RPO=0 and RTO<1 min for a VMware environment across two data centres 60 km apart – design?"** → Metro stretched: MetroCluster or SnapMirror Active Sync, third-site mediator, ≤ 5 ms RTT, dedicated redundant dark fibre/DWDM, vSphere Metro Storage Cluster (vMSC) with host-site affinity, PSP/ALUA & uniform vs non-uniform access, split-brain behaviour tested.
2. **"Sync replication slows the database. Why and what do you do?"** → Added RTT per commit, link jitter/loss; place logs on faster path, co-locate writers, reduce distance, use near-sync/async + app-level replication for DR, ensure link QoS.
3. **"What's the most common DR failure?"** → Untested failback, missing dependencies (DNS/AD/certs/licences), stale credentials, runbook rot, replicated corruption, insufficient DR capacity/bandwidth.
4. **"Quorum and why a third site?"** → Odd-voter majority and independence; prevents split-brain.

## Key takeaways

- Choose by **RPO/RTO + distance + cost**; sync = zero RPO but pays latency; async = flexible but loses data.
- **Quorum/fencing** prevent split-brain; a third-site mediator is standard for active/active.
- Replication ≠ backup: you need snapshots/immutable copies against logical failure.
