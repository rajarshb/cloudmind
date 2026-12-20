# 20 · Storage Troubleshooting Methodology (Vendor-Neutral)

> **Level:** Intermediate → IC6
> **Goal:** A disciplined approach that works on any storage system: isolate the layer, gather evidence, change one thing at a time, and communicate clearly during incidents.

---

## 0. Start from zero: how to troubleshoot anything, even something you have never seen

### 0.1 Troubleshooting is a skill with a method, not a memory test

Beginners try to remember "if error X then do Y". That fails the first time something new happens. Experts use a method that works on unfamiliar problems: **reduce the unknown by testing, one question at a time.**

> **Analogy: a doctor.** They ask "what hurts, since when, what changed?", take measurements (temperature, blood pressure), form hypotheses ranked by likelihood and danger, run the cheapest informative test first, and treat the symptom while looking for the cause.

### 0.2 The method

![Troubleshooting bisect](assets/27-troubleshooting-bisect.svg)

1. **Define the problem precisely.** "Slow" is not a problem statement. "Writes to `/data` took 30 ms instead of 1 ms, starting at 14:05, on hosts db01-db04 only" is.
2. **Ask what changed.** Deployments, firmware, network changes, new workloads, snapshots/backup schedules, capacity thresholds. Most problems follow a change.
3. **Check health first.** Failed disks, failover in progress, link down, nearly-full pool, running rebuild. Cheap, and often the answer.
4. **Measure and compare.** What is normal? Compare with last week, with a healthy host, with the other end of the path.
5. **Partition the path.** Test the middle of the stack to decide which half has the fault; repeat.
6. **Hypothesise and test one thing at a time.**
7. **Mitigate first, root-cause second.** Stop the bleeding (throttle the noisy job, fail over, reroute) before the investigation.
8. **Verify, document, prevent.**

### 0.3 The stack as a checklist

Whenever a path fails or slows, you can walk it in order and ask at each layer *"is there an error or an unusual number here?"*:

```
Application → OS/filesystem → multipath → HBA/NIC → cable & optics → switch/fabric →
array port → controller (CPU, cache) → back-end (disks)
```
Each layer has its own tools (chapter 05, 06, 07, 17). Knowing *which layer owns which symptom* makes you fast:

| Symptom | Most likely layer |
|---|---|
| `I/O error`, path down in `dmesg` | cable / optics / HBA / switch |
| Only some paths alive | zoning, VLAN, one fabric, bad SFP |
| `Stale file handle`, mount fails | NAS export/volume state / permissions |
| Latency spikes at the same time daily | scheduled jobs (snapshots, backups, dedupe) |
| Slow only for writes | NVRAM/CP backlog, disks full, sync replication distance |
| Slow only for one host | host queue, multipath, ALUA, CPU |
| Throughput capped at a fixed number | link speed, QoS ceiling, single-connection limit |
| "No space" but space free | snapshots, inodes, quota, thin pool |

### 0.4 A worked example: "NFS clients hang after a network change"

1. *Define:* all clients of `nas01` hang on access; started 10:20; a switch change happened at 10:15.
2. *Health:* NAS healthy; no failovers. So the fault is probably the path.
3. *Measure:* `ping nas01` works. Mounts are `hard`, processes in `D` state. `nfsstat -rc` shows retransmissions rising.
4. *Partition:* small packets work (ping), large fail? Try `ping -M do -s 8972 nas01` (a jumbo frame): **fails**. The new switch config has MTU 1500, the NAS and clients use 9000: large NFS reads are being silently dropped.
5. *Mitigate:* revert the switch change (or set MTU consistently).
6. *Verify:* retransmissions drop to zero, processes leave `D` state.
7. *Prevent:* add MTU to the change checklist and monitor retransmit rate.

Notice that **no one needed to memorise "NFS + MTU = hang"**: the method of comparing "small works, big doesn't" found it.

### 0.5 Evidence you can collect on any Linux host

```bash
dmesg -T | grep -iE "scsi|nvme|nfs|iscsi|multipath|I/O error"   # kernel's view of errors
iostat -x 1 5                                                    # latency and queue per device
multipath -ll                                                    # path health
ip -s link / ethtool -S eth0                                     # network errors and drops
ss -ti dst <storage-ip>                                          # TCP retransmits, rtt
df -h ; df -i ; lsof +L1                                         # space, inodes, deleted-but-open files
```

### 0.6 Actions to pause before taking

Some "fixes" make things worse or are irreversible. Stop and think before: pulling a drive during a rebuild, force-unmounting with active I/O, repairing a filesystem before taking a copy, deleting snapshots that replication depends on, rebooting both controllers, running `resync` in the wrong direction, or changing global settings during peak.

### 0.7 Communicating during an incident

Technical skill is half of it. Every 15-30 minutes say: **impact** (who is hurting and how), **scope**, **what we know**, **what we've done**, **next step and when you'll update again**. Calm, factual updates build trust and let others plan.

---

## 1. The 7-step loop (reference section)


1. **Clarify & scope:** What is failing (read/write/latency/connectivity)? Who/what is affected (one host, one app, one tenant, all)? Since when? What changed (deploys, firmware, network, capacity)? Is there a workaround?
2. **Check the obvious & health:** alarms, failed components, degraded RAID, capacity full, failovers, link state, time sync.
3. **Reproduce/measure:** capture a **baseline vs now**, from at least two vantage points.
4. **Partition the path:** host → HBA/NIC → fabric/network → array front-end → controller → back-end → media; bisect by testing from another host, another path, another LUN.
5. **Form hypotheses, rank by likelihood × cost to test;** test one at a time.
6. **Fix or mitigate** (throttle, failover, reroute, roll back) → then **root cause** later if the incident demands speed.
7. **Verify, document, prevent** (postmortem, alerts, runbook).

> "Stop the bleeding first, find the cause second." IC6 engineers communicate status every 15–30 minutes and separate *mitigation* from *root cause*.

## 2. Layer-by-layer evidence table

| Layer | Evidence/tools |
|---|---|
| **Application** | App logs, query latency, thread dumps, concurrency/queue depth |
| **OS / filesystem** | `dmesg -T`, `/var/log/messages`, `journalctl -k`, `iostat -x`, `vmstat`, `pidstat -d`, `lsof`, mount options, `df -i`, `findmnt` |
| **Block layer / multipath** | `multipath -ll`, `multipathd show paths`, `lsscsi`, `cat /sys/block/sdX/device/state`, timeouts (`/sys/block/sdX/device/timeout`) |
| **HBA/NIC** | `ethtool -S`, `ip -s link`, `lspci`, firmware/driver versions, `systool -c fc_host`, `/sys/class/fc_host/*/statistics` |
| **Fabric/network** | Switch counters (CRC, discards, drops, pause frames), `show interface`, SFP DOM, LACP, MTU/PMTUD tests, `tcpdump`, `ss -ti`, `mtr` |
| **Array front-end** | Port stats, LIF/target status, session counts, protocol-specific counters |
| **Controller** | CPU, cache hit ratio, NVRAM/journal state, background jobs |
| **Back-end/media** | Drive errors/latency, rebuilds, scrubs, SMART, shelf/expander/cable logs |
| **Facility** | Temp, power events, vibration |

## 3. Key Linux kernel messages to recognise

```
sd 3:0:0:1: [sdb] tag#12 FAILED Result: hostbyte=DID_ERROR driverbyte=DRIVER_OK       → transport error
SCSI error: return code = 0x00070000 / DID_TRANSPORT_DISRUPTED                         → path dropped (iSCSI/FC)
blk_update_request: I/O error, dev sdb, sector 123456                                    → read/write failed
EXT4-fs error / XFS (dm-3): metadata I/O error → shutdown                                → FS shutdown after I/O errors
nfs: server X not responding, still trying / timed out                                   → NFS stall (hard mount)
iscsid: connection1:0: ping timeout of 5 secs expired                                    → network/target stall
lpfc/qla2xxx: ... Link down / RSCN / Dev loss timeout                                    → FC link/zone event
nvme nvme0: I/O 123 QID 4 timeout, aborting                                              → NVMe timeout
multipathd: sdb: path down / checker failed / queueing                                    → multipath events
Out of space / No space left on device  (check df -h AND df -i AND quotas AND snapshots) → ENOSPC variants
```

## 4. Classic problem patterns and fast discriminators

| Pattern | Discriminator |
|---|---|
| **One host slow** | Host-side: queue depth, CPU, HBA, multipath; compare with other hosts → host problem |
| **All hosts slow, same time** | Array/fabric-wide: CPU, failover, rebuild, snapshot storm, ISL congestion |
| **Slow only at certain times** | Scheduled jobs (backup, dedupe, snapshot, scrub, replication), batch workload, cron |
| **Slow only on writes** | NVRAM/cache full, destage/CP backlog, sync replication RTT, parity/rebuild, RAID penalty, full aggregate |
| **Slow only on reads** | Cache misses/cold tier, HDD overload, fragmentation, tier retrieval, read-ahead, noisy neighbour |
| **Throughput capped at constant** | Link speed/negotiation, single-flow limit, QoS ceiling, rate limiter, LACP hash |
| **Intermittent errors/timeouts** | Bad optics/cable (CRC), flapping links, firmware bug, microbursts, MTU |
| **Everything fine, app timeouts** | DNS/LDAP slow, auth (Kerberos) delays, lock contention, app-level config |
| **Space "missing"** | Snapshots/clones, deleted-but-open files (`lsof +L1`), thin overcommit, inode exhaustion, reserve |

## 5. Packet and trace evidence (when it's the network)

```bash
tcpdump -i eth0 -s 128 -w /tmp/nfs.pcap host 10.1.1.5 and port 2049
# Wireshark: tcp.analysis.retransmission, tcp.analysis.zero_window, nfs.time (> 0.1)
nstat -az | egrep "Retrans|TCPTimeouts|TCPLostRetransmit"
ss -tin state established '( dport = :3260 )'        # iSCSI: rtt, retrans, cwnd
ethtool -S eth0 | egrep -i "err|drop|discard|pause|crc"
```
For FC: capture on switch (SPAN/analyzer, FC Trace), check `tx_credit_zero`, `TxWt`, `timeout discards`, `link failures`.

## 6. Latency attribution exercise (do this in interviews)

Given: app 20 ms, host `await` 18 ms, array front-end latency 0.6 ms.

- Host `await` includes queueing in kernel + HBA + network + array → 17.4 ms missing.
- Hypotheses ranked: (1) **host/HBA queue saturation** (queue depth too low/high; check `aqu-sz`), (2) **path/ALUA** (non-optimised or one path overloaded), (3) **fabric congestion/slow drain** (BB credits), (4) **retransmits** (iSCSI/NFS), (5) CPU starvation.
- Tests: compare `await` per path (`iostat -x` for each sdX), `multipath -ll`, switch counters, run `fio` from another host.

## 7. Incident communication template

```
[INC-1234] Status update (T+30m)
Impact:    Orders DB latency 20× normal since 14:05; ~30% requests failing
Scope:     Hosts db01–db04 (FC fabric A); others OK
Cause:     Under investigation — suspected slow-drain on fabric A switch port 1/12
Mitigation: Paths to fabric A disabled on db01–04; traffic on fabric B; latency recovered 14:40
Next:      Replace SFP, analyse port counters; update at 15:30
Owner:     <name>   Incident commander: <name>
```
Key: impact → scope → what we know → what we did → next update time.

## 8. Dangerous actions: pause before doing

- Pulling a "failed" drive that may not be the failed one; swapping during RAID rebuild.
- Force-unmounting/`umount -l` with active I/O; `kill -9` on D-state processes won't help.
- `fsck`/`xfs_repair` on a mounted/replicated LUN; running repair before taking a snapshot/backup copy.
- Deleting snapshots to free space without checking replication/baseline dependencies.
- Rebooting both controllers/nodes in an HA pair; forced takeovers during an active rebuild.
- Breaking mirrors/replication in an unplanned way; running `snapmirror resync` in the wrong direction (data loss).
- Changing multipath/timeouts cluster-wide at peak.
- "Fixing" with `echo 3 > /proc/sys/vm/drop_caches` in production (hurts performance, hides problems).

## 9. Interview Q&A chain

1. **"A database freezes for 30 seconds every few hours."** → Look at dmesg for path failover/timeouts, multipath `queue_if_no_path`, snapshot/replication schedule, controller CP/GC, switch link flaps, scrub, HBA firmware; correlate timestamps across host, switch, array.
2. **"After a network change, NFS clients hang."** → MTU mismatch (PMTUD black hole), LACP/hash, VLAN trunk, firewall/conntrack, routing asymmetry, ARP, `tcpdump` for retransmits/zero-window, `rpcinfo`.
3. **"RAID group degraded and another disk logs errors."** → Preserve data first: verify backups/replica, throttle workloads, avoid unnecessary power cycles, vendor-guided replacement, scrub after rebuild, check enclosure/cable for common cause.
4. **"How do you handle an incident where the vendor says 'not our problem'?"** → Provide evidence (timelines, counters, packet captures, AutoSupport), reproduce with minimal case, escalate with severity & business impact, keep ownership.

## Key takeaways

- **Partition the path** and measure at multiple points; hypotheses must be testable.
- Prefer **mitigation first**, then root cause; communicate with a consistent template.
- Know the dangerous actions and avoid irreversible steps without a safety net.
