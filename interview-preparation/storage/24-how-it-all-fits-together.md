# 24 · How It All Fits Together: Dependencies, Coupling and Failure Propagation

> **Level:** Intermediate → IC6 (this is the chapter that separates "knows the parts" from "understands the system")
> **Goal:** See storage as one connected machine. Learn how each component depends on others, how a problem in one place shows up somewhere else, and how to reason about the blast radius of any change or failure.

---

## 0. Start from zero: why "knowing the parts" is not enough

Chapters 01-20 taught the components one at a time: media, RAID, filesystems, SAN, NAS, object, data centre, efficiency, snapshots, DR, NetApp. Real outages almost never stay inside one component. A dirty fibre connector (physical layer) becomes a database timeout (application layer) three steps later. A new snapshot policy (data protection) becomes a full pool (capacity), which becomes failed replication (DR), which becomes a read-only volume (application). Senior engineers are valuable because they can **trace those chains in both directions**: from a symptom down to its root cause, and from a proposed change up to everything it might hurt.

Two simple ideas organise everything in this chapter:

1. **Dependency:** *A depends on B* means A cannot work properly if B does not. Dependencies form a stack (below).
2. **Coupling:** *A and B are coupled* means a change in one affects the other, often **through a path you don't see on any diagram** (a shared resource, a timer, a limit, a feedback loop). Hidden coupling is the source of "how did *that* cause *this*?" incidents.

### 0.1 The dependency stack: failures travel up, load travels down

![The dependency stack](assets/28-dependency-stack.svg)

Read the diagram from the bottom up for **failures**: if the facility loses cooling, drives overheat, drives fail, RAID rebuilds, the array slows, hosts see latency, the application times out. Read it from the top down for **load**: if the application suddenly issues ten times the writes, that pressure lands on multipath queues, the fabric, array ports, CPU, NVRAM, RAID and finally the media.

Two rules fall out of this:

- **A symptom is usually several layers above its cause.** "The database is slow" might be an optic, a zone, a CPU, a full aggregate or a backup job. Never stop at the layer where the symptom appears; that's why the troubleshooting method (chapter 20) partitions the path.
- **A change is dangerous in proportion to how many layers above it depend on it.** Changing a switch MTU touches every storage protocol above; changing a snapshot label touches one volume's replication.

## 1. One volume, end to end

The best way to feel the coupling is to follow a single volume through every layer.

![One database volume end to end](assets/30-one-volume-end-to-end.svg)

Take a PostgreSQL database that needs ~1 ms write latency, on a 500 GB LUN. Here is everything that must be true for it to work, and what each dependency gives and risks:

| Component | What it provides | Depends on | If it fails or is misconfigured | How you'd notice |
|---|---|---|---|---|
| **PostgreSQL** | Transactions | Filesystem fsync() returning quickly | Commits stall | Slow queries, WAL write waits |
| **XFS on LVM** | Names → blocks, caching | Block device below it | Filesystem remounts read-only after I/O errors | `dmesg` XFS errors |
| **dm-multipath** | One device from N paths | Timers (`dev_loss_tmo`, `no_path_retry`), ALUA info | Wrong policy → I/O hangs forever or errors instantly | `multipath -ll` path states |
| **HBA / NIC + driver** | Speaking FC/iSCSI | Firmware/driver matching IMT | Resets, timeouts | `dmesg`, HBA counters |
| **Optics and cables** | Physical link | Cleanliness, bend radius, power levels | CRC errors, flaps | Switch port error counters |
| **Switch / fabric** | Routing, zoning/VLAN | Zoning, MTU, ISL capacity, credits | Hosts lose paths; slow-drain congestion | `show zoneset`, port counters |
| **Array FC/iSCSI LIFs** | Presenting LUN | Node up, LIF on right port, igroup mapping | LUN invisible or half the paths | `lun mapping show`, host `multipath` |
| **Controller CPU & NVRAM** | Handling I/O, acknowledging writes | Not saturated; partner alive (NVRAM mirror) | Latency spikes, back-to-back CPs | Latency centers, `sysstat` |
| **WAFL / RAID** | Layout, parity, snapshots | Free space in aggregate | Slow writes when aggregate is nearly full | Aggregate % used, CP type |
| **SSDs** | Durable storage | Firmware, wear, temperature | Slow drive drags the RAID group | SMART, disk latency |
| **Snapshot + SnapMirror** | Protection | Free space, intercluster links, common snapshot | Lag grows silently, RPO is violated | `snapmirror show` lag-time |
| **Facility** | Power, cooling, rack | A/B feeds, headroom, temperature | Drives fail, whole rack lost | Environmental sensors, rack PDU |
| **People & process** | Changes, response | Runbooks, change control, monitoring | Most outages begin with a change | Change log vs incident time |

**Exercise:** pick any row and answer: (1) what depends on it? (2) what does it depend on? (3) what breaks first if it fails? (4) how would I know? Doing this for the components in your own environment is the best design review you can run.

## 2. The coupling catalogue: hidden wires between components

Each entry is **A ↔ B**, the mechanism that ties them, the symptom when it bites, and how to loosen the coupling.

### 2.1 Capacity ↔ snapshots ↔ replication ↔ retention
- **Mechanism:** snapshots hold old blocks (space = change rate × retention). SnapMirror relies on a *common snapshot* and sends snapshot deltas. Thin provisioning promises more than exists.
- **Symptom:** "I deleted 1 TB but nothing freed"; pool fills; autodelete removes the snapshot SnapMirror needs, forcing a full re-baseline over the WAN; volumes go read-only.
- **Decouple:** alert on **physical** free space, autodelete that protects replication baselines, per-volume retention matched to change rate, quotas, and capacity runway that includes snapshots and DR copies.

### 2.2 Free space ↔ write performance
- **Mechanism:** WAFL needs contiguous free space to write full stripes; SSDs need spare blocks for garbage collection (write amplification rises as they fill).
- **Symptom:** same workload, growing latency as the aggregate or drives approach full; back-to-back CPs.
- **Decouple:** keep aggregates below ~85-90%, over-provision SSDs, expand *before* the cliff, not at it.

### 2.3 Utilisation ↔ latency (the hockey stick)
- **Mechanism:** queueing: response time ≈ service time ÷ (1 − utilisation).
- **Symptom:** 70% busy looks fine, 90% is ten times slower; small bursts tip the system over.
- **Decouple:** size to ≤ 60-70% sustained; QoS to cap batch jobs; spread load.

### 2.4 HA pair ↔ failover performance
- **Mechanism:** after takeover, one node carries two nodes' load, and NVRAM mirroring is lost until the partner returns.
- **Symptom:** a controller failure that "worked" (no data loss) becomes a performance outage because the survivor is overloaded.
- **Decouple:** each node < ~50% of CPU/throughput; test failover under load; QoS ceilings that apply during failover.

### 2.5 RAID rebuild ↔ foreground performance ↔ risk of data loss
- **Mechanism:** rebuilds read every surviving disk; large drives take days; the group has reduced or no protection throughout.
- **Symptom:** latency rises during rebuild; a second disk or an unreadable sector appears mid-rebuild.
- **Decouple:** RAID 6/triple parity, declustered RAID, hot spares of the right type, proactive disk copy, scrubs, mixing drive batches, throttling rebuild priority.

### 2.6 Data reduction ↔ CPU ↔ latency ↔ encryption
- **Mechanism:** dedupe, compression and encryption consume controller CPU; encrypted or compressed data defeats dedupe/compression downstream.
- **Symptom:** efficiency ratio far below the quote; CPU high during inline processing; "host-encrypted database reduces 1:1".
- **Decouple:** measure ratios on *your* data, encrypt at the array after reduction, leave headroom on CPU, schedule post-process jobs off-peak.

### 2.7 Network ↔ storage protocol ↔ multipath ↔ application timeouts
- **Mechanism:** a packet drop becomes a TCP retransmit (milliseconds to seconds) or an FC credit stall; protocols time out; multipath fails over after *its* timer; the application has *its own* timeout.
- **Symptom:** the app times out and crashes while the storage layer was still failing over; or the path took 30 s to fail while the app only tolerates 10 s.
- **Decouple:** make the timers **nest**: network/FC detection (seconds) < multipath failover < OS device timeouts < application timeout. Clean optics, consistent MTU, tested failover.

### 2.8 Distance ↔ synchronous replication ↔ write latency ↔ application design
- **Mechanism:** every write waits for the remote ack: ~1 ms per 100 km of fibre plus equipment.
- **Symptom:** a database commit rate halves after "turning on DR".
- **Decouple:** keep sync to metro distance, use async for far sites, put commit-critical logs on the lowest-latency path, or use application-level replication.

### 2.9 Quorum ↔ network ↔ availability
- **Mechanism:** clusters, Ceph MONs, MetroCluster and Active Sync keep serving only with a majority of voters. The votes travel over the network.
- **Symptom:** a network partition causes a healthy site to stop serving (by design) or, if misdesigned, two sites both serve (split-brain).
- **Decouple:** odd voters in independent failure domains, a third-site witness on a different path, documented preference rules, tested partitions.

### 2.10 Time ↔ authentication ↔ access
- **Mechanism:** Kerberos (SMB, NFS-krb5) rejects tickets if clocks differ by more than ~5 minutes; TLS certificates depend on time; logs and replication schedules depend on it.
- **Symptom:** "Access denied" for everyone after an NTP failure, with nothing wrong in storage.
- **Decouple:** redundant NTP sources, monitor offset on storage nodes, alert on drift.

### 2.11 DNS / Active Directory ↔ NAS access
- **Mechanism:** CIFS needs AD, DNS SRV records and a machine account; NFS name mapping needs LDAP; load-balanced DNS names point clients at LIFs.
- **Symptom:** shares unreachable though the array is healthy; mounts go to a stale IP.
- **Decouple:** several DNS/AD servers, health checks, name-service caches, documented dependencies in the service catalogue.

### 2.12 Cluster interconnect ↔ indirect data path ↔ latency
- **Mechanism:** when a client's LIF is on a different node than the volume, data crosses the cluster network.
- **Symptom:** unexplained added latency; saturated cluster ports during rebalancing or volume moves.
- **Decouple:** LIF placement matching volume owner, pNFS/SMB referrals, dedicated cluster network sized for peak, throttle volume moves.

### 2.13 Schedules ↔ schedules (snapshots, SnapMirror, dedupe, backups)
- **Mechanism:** jobs on the same system compete for CPU, disk and network; one job's output is another's input (snapshot → mirror).
- **Symptom:** latency spikes on the hour; SnapMirror always "in progress"; backups overlapping.
- **Decouple:** stagger and document a single schedule map; QoS on background jobs; make mirror schedules slower than snapshot creation but shorter than the RPO.

### 2.14 Facility ↔ drives ↔ rebuild load
- **Mechanism:** heat and vibration raise failure rates; a cooling event can fail many drives at once; power feed loss removes capacity.
- **Symptom:** correlated failures: a cluster of disk failures in one rack.
- **Decouple:** monitor drive temperature, spread HA pairs and mirrors across racks and feeds, keep A/B each below ~50%.

## 3. Failure chains: tracing the propagation

### 3.1 A dirty fibre connector becomes a database outage
```
Dirty optic                → CRC errors / light-level drops           (physical)
→ frames corrupted         → retransmit or FC link resets             (link)
→ path flaps               → multipath marks path failed/active       (OS)
→ failover to other path   → in-flight I/O queued (queue_if_no_path)  (OS)
→ queue grows              → fsync() stalls                           (filesystem)
→ DB commits wait          → app timeouts, connection pool exhaustion (application)
→ retries / reconnect storm → extra load on array and fabric          (amplification)
```
**Lesson:** the root cause was one connector, but every layer above reacted. Cheap hygiene (clean optics, monitor CRC counters) prevents expensive incidents.

### 3.2 A snapshot policy becomes a full pool
```
Hourly snapshots on a high-churn volume → snapshot space grows 20 GB/h
→ volume autosize grows it to its limit → aggregate free space drops under 15%
→ WAFL slower (CPs longer) → latency rises on ALL volumes in the aggregate
→ aggregate 98% full → volume offline/read-only → application outage
→ SnapMirror also fails (destination or baseline problem)
```
**Lesson:** a *data protection* change caused a *performance* incident and then an *availability* incident. Capacity must be modelled with retention and churn.

### 3.3 A cooling fault becomes a data-loss scare
```
CRAC unit fails          → rack inlet 35 °C → drive temps 55 °C
→ error rates rise       → several drives fail within hours
→ multiple RAID groups degraded → rebuilds start simultaneously
→ rebuild load slows foreground I/O → latency alarms
→ a second failure in a group (RAID-DP) → risk of data loss; failover to DR considered
```
**Lesson:** correlated failures defeat RAID's independence assumption. Facility monitoring is storage monitoring.

### 3.4 A "harmless" MTU change
```
Switch config sets MTU 1500 on a storage VLAN; hosts/array use 9000
→ small packets (login, ping) work; large (8 KB I/O) silently dropped
→ iSCSI/NFS retransmit → timeouts → hard-mounted NFS clients enter D state
→ applications freeze though "everything is up"
```
**Lesson:** partial failure ("small works, big fails") is a classic network coupling signature.

## 4. Design principles for taming coupling

1. **Limit blast radius.** Divide into independent cells: separate aggregates, clusters, fabrics, racks, tenants, so one failure or bad change hits only one cell.
2. **Make dependencies explicit.** Keep a living map: host → paths → zones → LIFs → volume → aggregate → node → rack → feed; plus DNS/AD/NTP/KMS/mediator. Check it before every change.
3. **Add headroom where coupling bites:** 50% per HA node, 15% free in aggregates, 60-70% utilisation, 50% per power feed, spare capacity for rebuild.
4. **Break feedback loops** with throttles and alerts (QoS, rebuild priority, replication throttle, autodelete guardrails).
5. **Align timers.** Write down every timeout from the wire to the application and make them nest correctly.
6. **Prefer independence over sharing for critical paths:** two fabrics, two power feeds, separate admin domains for backups.
7. **Test the couplings:** pull a cable, fail a node, partition the network, fill a test volume, practise failback, in a safe environment, on a schedule.

![Four feedback loops](assets/29-feedback-loops.svg)

## 5. Change-impact checklist (before you press Enter)

| If you change... | Ask: what else depends on it? |
|---|---|
| Switch MTU / VLAN / zoning / port-channel | Every storage protocol on it; replication links; cluster network; both fabrics? |
| Multipath or iSCSI/NFS timers | Failover time vs application timeout; all hosts of that OS |
| Snapshot schedule or retention | Space, replication baselines, backup windows, DR RPO |
| Volume size, autosize, thin settings | Pool free space, overcommit ratio, alerts |
| QoS limits | Noisy neighbours *and* the protected workload; behaviour during failover |
| Aggregate/RAID changes, add disks | Irreversibility, rebalancing, performance during reallocation |
| Efficiency (dedupe/compression/encryption) | CPU headroom, ratios, existing data, replication |
| Firmware/ONTAP upgrade | IMT matrix for hosts/HBAs/multipath, rolling order, rollback, mixed-version behaviour |
| LIF/port/IP changes | DNS, firewall, export policies, clients' mounts, zoning (FC) |
| Replication topology/schedule | Link bandwidth, source/dest capacity, failback plan |
| Time, DNS, AD, KMS, certificates | Kerberos, TLS, encryption keys, every client |
| Power/cooling/rack moves | A/B feed headroom, HA/mirror separation, remaining capacity |

## 6. Interview Q&A chain

1. **"A database is slow. Where could the cause be, and how are those layers related?"** → Walk the stack from application to facility; show you understand a symptom sits above its cause; name the measurements at each boundary (host await vs array latency, path state, port errors, aggregate fullness, CP type).
2. **"Why did enabling snapshots cause a performance problem?"** → Churn × retention consumed space; free space fell; WAFL/SSD write cost rose; background deletion work; replication baselines. Capacity and performance are coupled through free space.
3. **"What is blast radius and how do you design for it?"** → The set of things hurt by one failure or change; cells, independence, staged rollouts, quotas.
4. **"Give me a case where two correct configurations were wrong together."** → e.g. multipath timeout 60 s and application timeout 15 s; each is individually sensible, together they guarantee app failure during a path loss.
5. **"How do you decide how much headroom to keep?"** → Identify each coupling that turns load into failure (failover, rebuild, hockey stick, free space, power feed) and size margin for each.

### Weak vs strong
| Weak | Strong |
|---|---|
| "The array is fine, so it's the network." | "The array's own latency is 0.5 ms and the host sees 15 ms, so the remaining 14.5 ms is in host queueing, multipath, HBA, cabling or fabric; I'd compare per-path numbers and check port counters." |
| "RAID 6 protects us." | "RAID 6 protects against up to two drive failures *if they are independent*. Correlated causes, such as heat, firmware or a shared shelf, are covered by placement, monitoring, replication and backups." |

## Key takeaways

- Components are **stacked dependencies**: failures propagate up, load propagates down.
- The dangerous parts are the **hidden couplings** (shared free space, timers, schedules, feedback loops, shared failure domains).
- Reason with chains: *symptom → layer → cause → amplifier → mitigation*, and before any change ask *what depends on this?*
- Limit blast radius, add headroom where couplings bite, align timers, and test failures on purpose.
