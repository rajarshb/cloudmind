# 22 · Interview Question Bank (Storage, Data Center, NetApp)

> Use this as a self-test. Cover the answer hints and try to answer aloud. Levels: **[B]** basic, **[I]** intermediate, **[A]** advanced, **[X]** IC6/architect.

---

## A. Fundamentals

1. **[B]** Block vs file vs object — give one workload for each. *→ Ch 01*
2. **[B]** IOPS vs throughput vs latency. *Throughput = IOPS × size.*
3. **[B]** What is a LUN? Initiator vs target?
4. **[B]** Raw vs usable vs effective capacity.
5. **[I]** What is queue depth and how does Little's Law relate IOPS, latency and QD?
6. **[I]** Why does a single-threaded app not benefit from a faster array?
7. **[I]** Explain RPO and RTO with an example for payroll vs web cache.
8. **[I]** What is a failure domain? List levels from disk to region.
9. **[A]** How would you characterise an unknown workload quickly? *iostat/ fio, size histogram, R/W ratio, working set.*
10. **[X]** Argue for/against building on-prem storage vs cloud for a 10 PB archive with unpredictable reads.

## B. Media and RAID

11. **[B]** Why are random reads on HDD slow? Rotational + seek latency.
12. **[I]** TLC vs QLC: endurance, use cases. What is DWPD?
13. **[I]** What is write amplification and how does over-provisioning/TRIM help?
14. **[I]** SAS vs SATA vs NVMe. Why NVMe has lower latency.
15. **[I]** RAID 5 vs 6 vs 10: capacity, penalty, rebuild risk.
16. **[I]** Compute RAID 5 write penalty and frontend IOPS for 24 × 10K SAS at 70/30 R/W.
17. **[A]** Explain the write hole and ways arrays avoid it.
18. **[A]** What is URE and why does it matter for big-drive rebuilds?
19. **[A]** Erasure coding 8+3 vs 3× replication: capacity, CPU, repair traffic, small-write cost.
20. **[A]** Declustered RAID – how does it shorten rebuilds?
21. **[X]** A new SSD batch shows rising uncorrectable errors across the fleet — what is your plan?

## C. SAN / Block networking

22. **[B]** FC vs iSCSI trade-offs.
23. **[I]** What are WWPN, FCID, FLOGI, PLOGI, PRLI?
24. **[I]** What is zoning; single-initiator vs smart zoning; why two fabrics?
25. **[I]** What is ALUA/ANA? What happens when a host uses non-optimised paths?
26. **[I]** `multipath -ll` shows only 2 of 4 paths. Steps to troubleshoot?
27. **[I]** Why use MTU 9000 for iSCSI and how to validate?
28. **[A]** What is a slow-drain device? How does BB credit starvation propagate?
29. **[A]** NVMe-oF transports compared (FC, TCP, RoCE). Which would you choose when?
30. **[A]** `no_path_retry queue` vs `fail` — implications.
31. **[X]** Design a migration from FCP to NVMe/FC with zero downtime.

## D. NAS (NFS / SMB)

32. **[B]** NFSv3 vs v4.x differences.
33. **[I]** hard vs soft mounts; `nconnect`; `rsize/wsize`; `noatime`.
34. **[I]** What causes `Stale file handle`?
35. **[I]** Root squash — what and why?
36. **[I]** SMB signing vs encryption; Kerberos vs NTLM.
37. **[A]** Multiprotocol access: security styles and name mapping.
38. **[A]** Why is metadata the bottleneck for small-file workloads? How to mitigate?
39. **[A]** pNFS and how it differs from `nconnect`.
40. **[X]** Design a global file platform for EDA (10⁸ files, 3 sites) — FlexCache vs replication.

## E. Object / SDS

41. **[I]** S3 strong consistency; multipart upload; versioning; object lock.
42. **[I]** What's the S3 equivalent of renaming a directory? (copy + delete per object.)
43. **[A]** Ceph architecture: MON, OSD, MGR, MDS, RGW; CRUSH; PGs.
44. **[A]** Ceph HEALTH_WARN: nearfull OSDs / slow ops / degraded PGs — response.
45. **[A]** Replication vs EC for object; failure domain rules.
46. **[X]** Design 50 PB archive with 11 nines durability, 3 sites.

## F. Data centre infrastructure

47. **[B]** What is a U? What is A/B power?
48. **[I]** Calculate power/cooling for 10 racks of 12 kW each (BTU/hr, tons).
49. **[I]** Hot/cold aisle containment; why blanking panels?
50. **[I]** DAC vs AOC vs fibre — when to use?
51. **[I]** What is oversubscription; what ratios for storage vs compute?
52. **[A]** Tier III vs IV; what does concurrently maintainable mean?
53. **[A]** Why can powering on a whole storage rack at once trip breakers?
54. **[X]** Plan a hardware refresh of 40 clusters in 12 months with zero customer impact.

## G. Efficiency, snapshots, backup, DR

55. **[B]** What is thin provisioning and its risks?
56. **[I]** Inline vs post-process dedupe; compression; compaction.
57. **[I]** Cache vs tier; what is FabricPool?
58. **[I]** Redirect-on-write vs copy-on-write snapshots.
59. **[I]** Why is a snapshot not a backup? 3-2-1-1-0.
60. **[I]** Synchronous vs asynchronous replication; effects on latency and RPO.
61. **[A]** Split-brain and quorum; role of Mediator/Tiebreaker.
62. **[A]** Design failback after an unplanned failover (what can go wrong?).
63. **[A]** Calculate WAN bandwidth for 3 TB/day change with 60% reduction and 8 h window.
64. **[X]** Protect against admin credential compromise and ransomware simultaneously.

## H. NetApp ONTAP

65. **[B]** Describe cluster → node → aggregate → SVM → volume → LUN.
66. **[I]** What is an SVM and why use multiple? What is the SVM root volume?
67. **[I]** FlexVol vs FlexGroup vs FlexCache.
68. **[I]** What is a LIF; which LIFs can migrate; why can't FC LIFs migrate?
69. **[I]** What is WAFL; what does "write anywhere" give you?
70. **[I]** Explain NVRAM/NVLOG and consistency points. What is a back-to-back CP?
71. **[I]** RAID-DP vs RAID-TEC; ADP.
72. **[I]** What is epsilon; what happens if quorum is lost?
73. **[I]** Walk through HA takeover and giveback.
74. **[I]** SnapMirror relationship types: DR, vault, unified; what is lag-time?
75. **[A]** How do SnapMirror incremental updates avoid scanning the file system?
76. **[A]** MetroCluster FC vs IP; switchover vs switchback; healing phases.
77. **[A]** SnapMirror Active Sync vs MetroCluster.
78. **[A]** Selective LUN Map; what must you do before moving a LUN's volume to another HA pair?
79. **[A]** Direct vs indirect data path; how to detect and fix.
80. **[A]** Explain `qos statistics volume latency show` and its latency centers.
81. **[A]** Snapshot reserve vs actual snapshot usage; why `df` looks odd.
82. **[A]** Volume at 95% but the host sees 50%: diagnose.
83. **[A]** What is SnapLock Compliance; tamperproof snapshots; MAV; ARP.
84. **[A]** Non-disruptive upgrade steps and pre-checks; rollback options.
85. **[A]** How does `volume move` work and what happens at cutover?
86. **[A]** FabricPool tiering policies and what happens on cold read.
87. **[X]** Plan a technology refresh from AFF A400 to the latest platform for 30 nodes with SAN+NAS, zero downtime.
88. **[X]** Explain how you'd standardise ONTAP across 15 clusters (golden config, compliance checks, automation).

## I. Performance and troubleshooting

89. **[I]** What does `iostat -x` `await`, `aqu-sz`, `%util` mean? Why is `%util` unreliable on NVMe?
90. **[I]** fio parameters for an OLTP-like test; common benchmarking mistakes.
91. **[A]** Array latency 0.5 ms vs host 15 ms — walk the path.
92. **[A]** Hourly latency spikes — list correlated jobs.
93. **[A]** NFS performance low but no errors — which counters?
94. **[A]** Describe the HA pair 50% rule and why it matters.
95. **[X]** Build an SLO framework and alerting for a 20 PB shared storage service.

## J. AI / HPC

96. **[I]** Why is GPU utilisation the key metric for AI storage?
97. **[A]** Explain parallel FS architecture (metadata vs data, striping).
98. **[A]** GPUDirect Storage — data path, when it helps/doesn't.
99. **[A]** Checkpoint write sizing for a 175B-parameter model; strategies to avoid stalls.
100. **[X]** Storage design for 4,000-GPU training: networks, tiers, failure domains, tenancy.

## K. Behavioural / leadership (IC6)

101. Tell me about the worst storage outage you handled — timeline, decisions, aftermath.
102. How have you reduced operational toil or incident rate by ≥ 30%?
103. Describe influencing a vendor/architecture decision against resistance.
104. How do you mentor engineers on incident response?
105. Describe a trade-off where you chose reliability over cost (or vice versa).

---

## Quick answer hints (self-check)

| # | Hint |
|---|---|
| 16 | `3000 / (0.7 + 0.3×4)` ≈ 1,579 IOPS (24×125=3000 backend) |
| 48 | 120 kW ⇒ 409,000 BTU/hr ⇒ ~34 tons cooling (plus losses) |
| 63 | 3 TB × 0.4 = 1.2 TB over 8 h ⇒ 1.2×10¹² / 28,800 = ~41.7 MB/s ≈ 333 Mb/s; provision ≥ 500 Mb/s |
| 70 | CP flushes NVLOG to disk; B2B = next CP starts before previous completes ⇒ client write stall |
| 78 | Add destination HA partner as **reporting node** (`lun mapping add-reporting-nodes`) before move |
| 82 | Snapshots, snap reserve, thin LUN vs volume, UNMAP, deleted-but-held files |
| 99 | ~16 B/param × 175 B ≈ 2.8 TB; for 60 s write ≈ 47 GB/s or use async/multi-level |

## Scoring yourself
- **IC4:** Correct definitions; knows commands; can follow a runbook.
- **IC5:** Explains *why*, isolates problems independently, does numbers.
- **IC6:** Frames trade-offs, designs for failure, plans operations/fleet, mentors, communicates in incidents, thinks in SLOs and risk.

---

# Model answers (worked, in teaching style)

*These are the kind of answers that sound like IC5-IC6: they define, explain the mechanism, give numbers, mention trade-offs and failure modes. Use them as a template for your own words; do not memorise them.*

### Q2 · IOPS vs throughput vs latency?
**IOPS** counts operations per second, **throughput** counts data per second, **latency** is how long one operation takes. They are linked: *throughput = IOPS × I/O size*, and with concurrency, *outstanding I/Os = IOPS × latency* (Little's Law). So "100,000 IOPS" alone is meaningless: at 4 KB it is 400 MB/s, at 1 MB it is 100 GB/s. A database cares about latency at a given IOPS; a backup cares about throughput. I'd always ask for the I/O size, read/write mix, queue depth and the latency target.

### Q15 · RAID 5 vs RAID 6 vs RAID 10?
RAID 5 stripes data with one rotating parity: it survives one disk failure and gives (N−1)/N capacity, but a small write costs four I/Os (read old data and parity, write new data and parity). RAID 6 uses two parities, survives two failures, capacity (N−2)/N, write penalty six. RAID 10 mirrors and stripes: 50% capacity, penalty two, fastest rebuild and best for random writes. For large HDDs I'd choose RAID 6 (or triple parity/declustered) because rebuilds take days and a second failure or an unreadable sector during the rebuild would lose data with RAID 5. Arrays that write full stripes (like WAFL) remove most of the penalty.

### Q22 · FC vs iSCSI?
Both carry SCSI commands. FC is a dedicated lossless, credit-based network with its own HBAs, switches and zoning: lowest and most predictable latency, more cost and specialised skills. iSCSI runs over ordinary Ethernet/TCP: cheaper and familiar, but you must engineer the network (dedicated VLANs, jumbo frames end to end, two independent paths) because TCP retransmits add jitter. Today the interesting choice is often NVMe/FC versus NVMe/TCP; I'd decide by existing skills and fabrics, latency targets and scale, not ideology.

### Q25 · What is ALUA and why does it matter?
Most arrays have two controllers and each LUN is owned by one. A host can reach the LUN through either, but through the non-owner the I/O has to be forwarded over the interconnect, which is slower and loads the partner. ALUA is how the array tells the host which paths are *active/optimised* (via the owner) and which are *active/non-optimised*. Multipath software prefers the optimised paths. If it is misconfigured, the host balances across all paths and latency quietly rises; during a failover the states swap and hosts must re-evaluate.

### Q34 · What causes `Stale file handle`?
An NFS file handle identifies a file by inode and generation number, not by name. If the file is deleted and the inode reused, or a volume is restored/reverted or its identity changes while a client still holds the old handle, the server answers that it does not recognise it: ESTALE. The fix is to reopen or remount; to prevent it, avoid restoring volumes under live clients and keep export/volume identity stable during moves and failovers.

### Q58 · Redirect-on-write vs copy-on-write snapshots?
In copy-on-write, new data overwrites in place and the old block is first copied to a snapshot area: an extra read and write on the first change of each block, so snapshots slow writes. In redirect-on-write (WAFL, ZFS) the new data goes to a new location and the pointer tree is updated; the snapshot is simply the old root pointer, so creation is instant, free, and there is no write penalty. The cost shows up as retained blocks, so space equals change rate × retention, and deleting data held by a snapshot frees nothing.

### Q60 · Synchronous vs asynchronous replication?
Synchronous acknowledges the write only after both sites have it: RPO zero, but every write pays the round trip (about 1 ms per 100 km of fibre), so distance is limited to metro. Asynchronous acknowledges locally and ships changes later, usually as snapshot differences: no latency penalty, works at any distance, but RPO equals the lag. Choose by business RPO and latency tolerance; and remember neither protects against deletion or corruption, because both copy mistakes faithfully.

### Q61 · What is split-brain and how do you prevent it?
If the link between two sites breaks, each side can't tell whether the other is dead. If both continue to accept writes, the copies diverge and can't be merged. Prevent it with an odd number of voters and a third-site witness/mediator: a site may keep serving only if it can reach a majority; otherwise it stops. Add fencing so the old primary cannot write after takeover. That's the same quorum idea as Ceph MONs and ONTAP cluster quorum.

### Q69-70 · What is WAFL, and walk me through a write.
WAFL (Write Anywhere File Layout) never overwrites blocks in place. A write lands in the RAM buffer cache and is logged in NVRAM (NVLOG), which is mirrored to the HA partner's NVRAM; then the client is acknowledged, so client latency is memory-speed. Every few seconds, or when half of NVRAM is full, a consistency point gathers the buffered writes, lays them out as full RAID stripes in free space (so parity is computed without reads), writes them, atomically updates the root, and frees the log. NVRAM is only read after a crash, to replay acknowledged writes. If clients write faster than a CP can flush, both NVRAM halves fill and WAFL must stall writers: a back-to-back CP, seen as write latency spikes. Because old blocks are never overwritten, snapshots are free and a crash always leaves a consistent tree.

### Q73 · Walk through HA takeover and giveback.
Each node mirrors its NVRAM to its partner and they share the disk shelves. When a node fails (detected through heartbeats), the partner takes ownership of its aggregates, replays the mirrored NVLOG so no acknowledged write is lost, brings up the failed node's NAS LIFs on its own ports and presents its LUN paths (ALUA states change). Clients see a pause of seconds; SMB3 continuously-available shares don't even disconnect. After repair, giveback returns the aggregates and LIFs. The design rule: keep each node below ~50% utilisation, or the survivor will be overloaded.

### Q76-77 · MetroCluster vs SnapMirror Active Sync?
MetroCluster mirrors an entire cluster between two sites: aggregates have two plexes (SyncMirror), NVRAM is mirrored to the remote DR partner, and each site holds a stopped shadow of the other's SVMs; on disaster the surviving site switches over with RPO zero for NAS and SAN. It's powerful but rigid and needs dedicated links/hardware. SnapMirror Active Sync works per volume/consistency group between two independent clusters, giving zero RPO with automatic transparent failover for selected SAN workloads, using a Mediator at a third site; it's flexible and cheaper but per-application. Both need quorum to avoid split-brain.

### Q82 · A volume is 95% full in ONTAP but the host sees 50% used. Diagnose.
Several layers can differ. First `volume show-space`: snapshots may be holding blocks (deleted data not freed), or the snapshot reserve is consumed. Second, thin-provisioned LUNs: the LUN looks half-used to the host but blocks deleted at the filesystem level were never returned to the array because UNMAP/TRIM wasn't issued (`fstrim`). Third, clones sharing blocks with a parent snapshot, or the volume's guarantee/autosize settings. Fix by deleting expired snapshots (checking SnapMirror baselines first), enabling space reclamation, growing the volume with autosize, and then fixing the cause (e.g. high-churn data in snapshotted volumes).

### Q91 · The array says 0.5 ms but the host says 15 ms. Where's the time?
Host latency = host queueing + HBA/NIC + network + array. If the array reports 0.5 ms, the other ~14.5 ms is outside it. I'd check host queue depth (`aqu-sz` in `iostat`), per-path latency and multipath state (non-optimised ALUA paths, a dead path with failover timeouts), switch/fabric counters (CRC errors, discards, slow-drain credits), TCP retransmits on iSCSI/NFS, MTU mismatches and host CPU saturation. I'd confirm by running a fio test from another host and comparing.

### Q98 · GPUDirect Storage: what and when?
Normally data goes storage → NIC → CPU memory → GPU memory, costing CPU cycles and memory bandwidth. GDS lets the NIC or NVMe DMA directly into GPU memory (cuFile API, nvidia-fs driver), skipping the bounce buffer. It helps when the host CPU or memory bandwidth limits throughput, with large sequential reads and a topology where the GPU and NIC/NVMe share a PCIe switch. It doesn't help if the storage servers or network are the limit, with small I/O, or with a poor PCIe layout (SYS/NODE paths).

### Q99 · Checkpoint write bandwidth for a 175B-parameter model?
About 16 bytes per parameter (weights, gradients/optimiser state) gives 175 × 10⁹ × 16 ≈ 2.8 TB. To write that in 60 seconds needs ~47 GB/s aggregate. If the training job stalls during the write, that's 60 seconds of idle GPUs per checkpoint; so either build a parallel file system that delivers that bandwidth, or checkpoint asynchronously (to local NVMe/RAM in seconds, then drain to shared storage), keep the last N checkpoints, and tier older ones to object storage.
