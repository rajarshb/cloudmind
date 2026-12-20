# 17 · NetApp Performance Analysis and Troubleshooting

> **Level:** Advanced → IC6
> **Goal:** A repeatable method to diagnose ONTAP performance and failure problems using the right counters at the right layer.

---

## 0. Start from zero: how to find out *why* storage is slow

Chapter 05 gave you the theory (latency, IOPS, queues). This section turns it into a method and walks through a complete worked case so you can see how a real investigation flows.

### 0.1 A time-honoured method: narrow the search by halves

The path from application to disk has many layers. Instead of guessing, **split the path in half and test which half contains the delay**, then split again.

```
Application ─ Host OS ─ HBA/NIC ─ Network ─ [ Array: front-end ─ CPU ─ NVRAM ─ Disks ] 
 |<------------ latency the host sees ----------->|        |<---- latency the array sees ---->|
```
1. Measure latency **at the host** (e.g. `iostat -x`: `await`).
2. Measure latency **inside the array** for the same volume.
3. If they match, the problem is *inside the array*; if the host sees much more, the extra time is **outside** (host queue, network, multipath).

### 0.2 ONTAP shows you *where inside the array* time is spent

ONTAP breaks a volume's latency into **components** ("centers"), so you can see which stage is slow instead of guessing:

| Component | Plain meaning | If it's large, suspect |
|---|---|---|
| **Network** | Time in the front-end protocol/port stack | Congested port, too many clients on one LIF, TLS/Kerberos overhead |
| **Cluster** | Crossing the cluster interconnect | The client's LIF is on a different node than the data (indirect path) |
| **Data** | The filesystem (WAFL) CPU work | Node CPU busy, metadata-heavy workload, background tasks |
| **Disk** | Waiting for the physical media | Disks busy/slow, aggregate full, rebuild running, SSD garbage collection |
| **QoS** | Held back deliberately by a limit | A QoS ceiling has been reached |
| **NVRAM / sync** | Waiting to log or mirror a write | Back-to-back CPs; slow HA/MetroCluster link |
| **Cloud** | Fetching cold data from object storage (FabricPool) | Reads hitting the cloud tier |

The command is `qos statistics volume latency show`. Seeing, say, 90% of latency in "Disk" immediately directs you at the disks and not at the network.

### 0.3 Worked case study: "the database got slow at 9:00"

**Report:** Orders DB write latency 1 ms → 30 ms since 9:00. Only that DB affected.

**Step 1: scope.** Is it just one volume or all? One host or many? Others fine, so the problem is specific to this workload's path or resources, not the whole array.

**Step 2: what changed?** Someone started a "reporting copy" job at 9:00 (`event log`, change tickets).

**Step 3: measure both ends.** Host `await` for writes = 30 ms; array volume latency = 28 ms. They match, so the delay is *inside the array*.

**Step 4: break down inside the array.** The latency components show most time in **NVRAM/Disk**. That points to writes stalling: back-to-back consistency points.

**Step 5: find the cause.** `qos statistics workload` shows another volume on the *same aggregate*, `vol_report_copy`, issuing 900 MB/s of writes. The aggregate's disks can't flush that fast, so NVRAM halves keep filling, and the Orders DB writes wait too.

**Step 6: mitigate now.** Apply a QoS ceiling (e.g. 200 MB/s) to `vol_report_copy`. Latency returns to ~1.2 ms within a minute.

**Step 7: prevent.** Move the report volume to a different aggregate or run it off-peak; add alerts on back-to-back CPs and aggregate free space; put QoS guardrails on all batch jobs.

**Lesson:** the *victim* (Orders DB) was not the *cause* (the report job). Tools like Active IQ Unified Manager automate exactly this "victim/bully" analysis.

### 0.4 What the key counters mean in plain English

- **CPU busy (node):** the controller's brains. Sustained >80-90% means everything on that node slows down.
- **Disk utilisation:** how busy the disks are. High + rising latency = disks are the limit.
- **CP type / back-to-back CP:** whether writes are keeping up (see chapter 13). `B`/`b` in `sysstat` = they're not.
- **Aggregate % used:** above ~85-90% free-space-hungry WAFL struggles to find room for full stripes; writes slow.
- **Indirect I/O:** traffic crossing the cluster interconnect. Fix by placing LIFs on the owning node.

### 0.5 The most common root causes, ranked by how often they really happen

1. **A noisy neighbour** on shared disks or CPU (fix: QoS, move workloads).
2. **Aggregate too full** (fix: free space, move, add capacity).
3. **Network problems** (retransmits, MTU mismatch, congestion, bad optics).
4. **Host configuration** (low queue depth, bad multipath/ALUA, too few threads).
5. **Background work** (dedupe, snapshot deletion, rebuild, replication, scans) colliding with peak hours.
6. **Genuine capacity limit**: the system is simply too small.

---

## 1. Method (always in this order) (reference section)


1. **Define the problem:** which workload (volume/LUN/client/app)? What metric (latency, throughput, errors)? When did it start/what changed? Baseline vs now?
2. **Health first:** failed disks, degraded RAID/ rebuild, failover active, link errors, LIFs not home, background jobs (scrub, dedupe, SnapMirror, volume move, reallocate).
3. **Locate the latency:** client/host vs array vs network.
4. **Locate the bottleneck inside ONTAP:** node CPU, disk utilisation, NVRAM/CP, cluster interconnect, QoS throttling, protocol/ LIF.
5. **Identify the workload / noisy neighbour** and change (QoS, move, tune).
6. **Verify with a measurement** (before/after).

## 2. Cluster-wide performance tools

| Tool | Use |
|---|---|
| **Active IQ Unified Manager (AIQUM)** | Dashboards, thresholds, *performance incidents*, top workloads, "Performance Explorer", latency breakdown per component |
| **Data Infrastructure Insights (Cloud Insights)** | Cross-stack (VM → network → storage) correlation |
| **System Manager** | Quick graphs (latency/IOPS/throughput per volume) |
| **ONTAP CLI** `statistics`, `qos statistics` | Live sampling |
| **Perf archive / perfstat (support)** | Deep dive bundles for NetApp support |
| **Harvest + Grafana/Prometheus** | Open-source metrics pipeline (NetApp Harvest) |

## 3. Key CLI views

```
# Latency by workload and by component ("where is the time spent?")
qos statistics volume performance show -iterations 10
qos statistics volume latency show -vserver svm1 -volume vol1 -iterations 10      # Network | Cluster | Data | Disk | QoS | NVRAM | ... in µs
qos statistics workload resource cpu show -node node1 -iterations 5                # per-workload CPU consumption
qos statistics workload resource disk show -node node1 -iterations 5               # per-workload disk utilisation
# Generic counters
statistics show-periodic -object volume -instance vol1 -counter avg_latency|total_ops|read_ops|write_ops|read_data|write_data -interval 5 -iterations 20
statistics show-periodic -object node -counter cpu_busy|total_ops|latency ...
# Node-level (nodeshell)
system node run -node node1 -command sysstat -x 1                   # CPU %, Net in/out, Disk read/write kB/s, Cache age, CP ty, Disk util
system node run -node node1 -command "statit -b" ... "statit -e"    # (priv advanced) per-disk util, per-raid group
system node run -node node1 -command "sysstat -M 1"                 # multiprocessor CPU breakdown by domain
system node run -node node1 -command "wafl scan status"             # background scanners (dedupe, delete, reclaim)
```

**Reading `sysstat -x 1` CP columns ("CP ty")**: `-` none; `T` timer; `F` NVRAM full; `B` back-to-back; `b` back-to-back with ahead; `:` continuation. Frequent **B/b** = NVRAM/CP bottleneck (write latency rises) → causes: disk/aggr too slow or full, too many writers, small aggregate/few drives, fragmentation, hardware/NVRAM size.

## 4. Where latency can come from – checklist

| Latency center | Meaning | Typical causes / fixes |
|---|---|---|
| **Network** (Client side) | Time in protocol stack/ port | Congestion, retransmits, MTU, duplex, LIF overload (too many clients on one port), TLS/Kerberos overhead |
| **Cluster interconnect** | Indirect access | LIF not on volume's node; saturated cluster ports; **move LIF or volume** |
| **Data** (WAFL) | CPU/buffer/ lock contention | Node CPU > 80–90%, heavy metadata, snapshot deletion, dedupe/compaction jobs, many small files; spread load, add nodes/FlexGroup |
| **Disk** | Media time | HDD overloaded (queue), RAID group imbalance, rebuild/scrub, SSD GC, aggregate nearly full; add disks, move volume to faster tier, add cache |
| **QoS policy** | Throttled by ceiling | QoS max reached → raise or tune; **QoS min** (floor) impact on others |
| **NVRAM** | Writes waiting for NVLOG space/mirroring | CP back-to-back; HA interconnect problems; write burst > flush capacity |
| **Cloud (FabricPool)** | Cold block retrieval | Reads hitting object tier; tune tiering policy/cooling days; network to bucket |
| **Sync mirror (SnapMirror Sync/MC)** | Remote ack time | Inter-site latency; link congestion |
| **Host/Client** | Outside ONTAP | HBA queue depth, multipath misconfiguration, CPU, TCP buffers, `nconnect`, application concurrency |

## 5. Frequent scenarios & playbooks

### 5.1 "Volume latency spikes every hour on the hour"
- Correlate with snapshot schedule, SnapMirror updates, dedupe schedule (`volume efficiency show -fields schedule`), backups scanning the file system, cron jobs.
- Look at `wafl scan status`, `snapmirror show -fields status`, `qos statistics volume latency`.
- Fix: stagger schedules, QoS cap background jobs, move efficiency jobs off peak, snapshot at lower frequency or CGs.

### 5.2 "Writes suddenly slow, reads OK" 
- Check `sysstat` for **B/b CPs**, aggregate free space (>90% used), disks (SSD GC or rebuild), HA interconnect/NVRAM mirroring errors, partner down (no mirroring → **NVRAM write-through** reduces performance in takeover/degraded HA).
- Check Snapshot deletion backlog (`system node run -command snap delete`), heavy overwrite workload on thin volumes, free-space reallocation.

### 5.3 "NFS clients slow but array shows low latency"
- Per-RPC latency from client (`nfsiostat`), network retransmits (`nstat -az | grep -i retrans`), TCP window/MTU mismatch, wrong LIF (indirect), NFS server threads (`vserver nfs show -fields tcp-max-xfer-size`), exports caching (`export-policy cache flush`), name-service latency (DNS/LDAP slow → **access check delays**).
- Check `vserver services name-service getxxbyyy` times; `diag` name service caches.

### 5.4 "SAN host sees 15–20 ms latency; array shows 0.5 ms"
- Host queue depth/path distribution, ALUA state (non-optimised), FC slow drain/ISL congestion, HBA firmware, multipath policy (`round-robin` vs `fixed`), VM vs datastore latency, CPU in hypervisor, zoning with too many paths.

### 5.5 "Throughput stuck at X Gb/s"
- Link speed negotiation, LACP hash (single flow can't exceed one member link), LIF distribution, SMB/NFS single connection limits (enable multichannel/`nconnect`), ports saturated at node, MTU, TSO/LRO offloads.

### 5.6 "Aggregate at 92% — what now?"
- Identify top consumers (`volume show-footprint`), snapshot overhead, orphaned clones, thin overcommit. Actions: delete/expire snapshots (carefully), volume move to other aggr, add disks (can't undo), FabricPool tiering, extend retention only after capacity.

### 5.7 "Node CPU at 95%"
- `qos statistics workload resource cpu show`: find top workload; check background tasks (dedupe/compression, snapmirror, volume efficiency scans, encryption, scanners like AV (Vscan)), inline efficiency on AFF; mitigate: QoS, move volumes to underused node, add HA pair, tune AV scanning, limit parallel SnapMirror.

### 5.8 Failed/failing disk, RAID degraded
```
storage disk show -broken ; storage aggregate show-status -aggregate aggr1 
storage disk show -container-type spare ; storage disk replace / storage disk fail -disk 1.0.12 -immediate false
event log show -message-name raid.*  ;   storage raid-options show
```
Verify spare availability (and spare **type match**), rebuild running (`storage aggregate show-status`), performance impact (`raid.reconstruct.perf_impact` priority).

### 5.9 Takeover happened — now what?
`storage failover show -fields takeover-reason`; check coredump (`system node coredump show`), cause (panic, power, network heartbeat, shelf/HA link), `event log show`, AutoSupport. Confirm **giveback** conditions (aggregates online, no pending issues) → `storage failover giveback`. Compare pre/post performance (a single node may be at 2× load).

## 6. Network checks (ONTAP + switch)

```
network port show -fields speed-oper,duplex-oper,mtu,health-status
network port ifgrp show ; network port show-status ... (counters)
statistics show -object nic_common -instance e0e -counter rx_errors|tx_errors|rx_dropped|tx_dropped|rx_crc_errors
network interface show -fields curr-node,curr-port,is-home,failover-policy
network ping -node node1 -destination 10.1.1.5 -packet-size 8972 -disallow-fragmentation true  # jumbo check
network connections active show -vserver svm1 -fields remote-ip,local-port,lif-name,service
```
Switch side: CRC/FCS, giants, drops, buffer/PFC counters, LACP status, port-channel hashing, STP topology changes.

## 7. Using Active IQ Unified Manager effectively
- Set **performance thresholds** (static, dynamic baselines), evaluate **incident analysis** (it identifies "victim" and "bully" workloads and the contended resource).
- Tag volumes by application/tier; use **Workload Analysis** to view latency components.
- Track capacity runway and risk events (RAID, config, unsupported versions).
- AutoSupport/Active IQ "Wellness" reports show risks (bugs, EOL, best-practice gaps).

## 8. Failure/diagnostic cheat sheet

| Symptom | First commands |
|---|---|
| Volume offline/not mounting | `volume show -fields state,junction-path`, `vserver show-protocols`, `event log show` |
| LUN not visible to host | `lun mapping show`, `igroup show`, `fcp initiator show`, zoning, `lun show -fields state`, SLM reporting nodes |
| Cluster "out of quorum" | `cluster show`, `cluster ring show`, network cluster ports, epsilon, time sync |
| SnapMirror failing | `snapmirror show -instance`, `event log show -message-name snapmirror*`, intercluster ping/MTU, space |
| CIFS auth failures | `vserver cifs check`, `cifs domain discovered-servers`, DNS SRV records, time skew, `security trace` |
| High CPU | `sysstat -M`, QoS workload resource CPU |
| Disk latency high | `statit`, `qos statistics workload resource disk show`, aggregate % used, rebuild running |
| Slow upgrades/boot | `system service-processor`, console, `cluster image show-update-progress` |

## 9. Interview Q&A chain

1. **"Latency on a volume jumped to 20 ms. Walk me through it."** → Health → scope (single workload or global) → latency breakdown (qos statistics) → resource check (CPU, disk, NVRAM) → what changed → remediate → verify.
2. **"What is a back-to-back CP and what causes it?"** → Writes arrive faster than flush completes; disks/aggr slow or full, CPU, few spindles/ small raid groups, workload burst; effect: write latency; fix: add drives/performance tier, reduce write burst/QoS, free space.
3. **"Difference between a noisy neighbour on CPU vs on disk and how you detect each."** → `qos statistics workload resource cpu/disk`; AIQUM incident "bully/victim".
4. **"How do you prove latency is not on the array?"** → Array internal latency per center vs host-observed; packet capture; fabric counters; compare multiple hosts; synthetic fio from a known-good host.
5. **"Why does an HA takeover degrade performance beyond 2×?"** → One node does the work of two, NVRAM no longer mirrored (reduced protection/optimisations), caches cold, LIFs/paths moved.

## Key takeaways

- Use the **latency-center breakdown** (`qos statistics volume latency show`) to avoid guessing.
- Check CP type, node CPU, aggregate fullness, and background jobs before blaming hardware.
- Most "storage slow" cases are **path, queue-depth, network, or noisy-neighbour** problems; prove it with data from both sides.
