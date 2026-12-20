# 23 · Study Plan, Labs and Cheat Sheet

> **Goal:** A practical path from zero to IC6-level storage competence, with free/low-cost labs and a one-page cheat sheet.

---

## 1. Twelve-week study plan (≈ 8–10 hours/week)

| Week | Focus | Chapters | Hands-on lab |
|---|---|---|---|
| 1 | Foundations: block/file/object, I/O path, vocabulary, media | 01, 02 | `lsblk`, `smartctl`, `fio` on a VM disk |
| 2 | RAID & erasure coding, filesystems | 03, 04 | `mdadm` RAID 6 build + fail/rebuild; LVM resize |
| 3 | Performance engineering | 05 | `fio` suite (4K rand, 1M seq, 70/30); `iostat`, `biolatency` |
| 4 | SAN: FC, iSCSI, NVMe-oF | 06 | **LIO/targetcli** iSCSI target + initiator + multipath VM lab |
| 5 | NAS: NFS/SMB | 07 | NFS server + clients (hard/soft, nconnect), Samba + Kerberos lab |
| 6 | Object & Ceph | 08 | MinIO + `mc`/`aws s3`; Ceph with `cephadm` or **Rook/microceph** |
| 7 | Data centre infrastructure & capacity | 09, 19 | Rack/power/cooling worksheet for a mythical 10-rack design |
| 8 | Efficiency, snapshots, DR | 10, 11, 12 | LVM/ZFS snapshots; replication with `zfs send/recv`; RPO calc exercises |
| 9 | **NetApp ONTAP architecture** | 13 | **ONTAP Simulator** (free for NetApp customers/partners) or **NetApp Lab on Demand** |
| 10 | NetApp operations & provisioning | 14, 16 | Create aggregates, SVM, volumes, LUN/igroup, NFS/SMB, FlexClone, volume move |
| 11 | NetApp data protection & performance | 15, 17 | SnapMirror between two simulators; break/resync; `qos statistics`; MetroCluster doc study |
| 12 | AI/HPC, design scenarios, mocks | 18, 20, 21, 22 | Lustre/BeeGFS container lab, 3 timed design mocks, 2 incident mocks |

**Daily rhythm:** 30 min reading, 30–60 min lab, 15 min flash recall (questions from chapter 22), weekly 60-min mock interview (record yourself).

## 2. Lab environments (low cost)

| Lab | How |
|---|---|
| **Linux storage lab** | VirtualBox/KVM VM with 6 extra virtual disks: mdadm, LVM, XFS/ext4, `targetcli`, NFS, Samba |
| **ZFS lab** | `zpool`, `zfs snapshot`, `zfs send | zfs recv`, compression/dedupe |
| **Ceph lab** | `microceph`, `cephadm bootstrap` on 3 small VMs, or Rook in kind/minikube |
| **MinIO lab** | Single/distributed MinIO, versioning, object lock, lifecycle |
| **ONTAP simulator (9.x)** | Free to NetApp customers/partners via NetApp Support site; run in VMware Workstation/Fusion/ESXi; evaluate cluster setup, SVM, volumes, SnapMirror (2 clusters) |
| **NetApp Lab on Demand (labs.netapp.com)** | Hosted labs: ONTAP admin, SnapMirror, Trident, etc. (check availability/account) |
| **Kubernetes + Trident** | kind/minikube with NFS/ONTAP simulator or `ontap-nas` to practise CSI |
| **fio / IOR / mdtest** | Benchmark everything you build; keep notes of "before/after" |
| **Network labs** | Containerlab/EVE-NG/GNS3 to practise VLANs, LACP, MTU issues |

## 3. Deliberate practice drills

1. **Break-fix:** have a friend (or script) break something: wrong MTU, missing zoning/igroup, full aggregate, export policy typo; you diagnose with commands only.
2. **Number drills:** daily compute IOPS↔MB/s, RAID penalty, replication bandwidth, rebuild time, power/cooling.
3. **Whiteboard drills:** draw the I/O path, WAFL write path, SnapMirror failover, FC login flow without notes.
4. **Teach-back:** explain a chapter in 5 minutes to a colleague (or rubber duck).
5. **Postmortem reading:** read 5 public storage-related postmortems; extract: trigger, detection, mitigation, root cause, preventive action.

## 4. Certifications & resources (optional)

- **NetApp:** NCDA (ONTAP administrator), NCIE-SAN/ Data Protection, NCSE; **NetApp University** free fundamentals courses; NetApp docs (docs.netapp.com), **Hardware Universe**, **Interoperability Matrix Tool**, TR (technical reports) such as TR-4015 (SnapMirror), TR-4067 (NFS), TR-4571 (FlexGroup), MetroCluster docs.
- **SNIA** (Storage Networking Industry Association) SCSP / SCSN & dictionary.
- **Books:** *Storage Networking Protocol Fundamentals* (James Long), *Understanding the Linux Kernel* (I/O), *Designing Data-Intensive Applications* (Kleppmann), *Systems Performance* (Gregg), *The Datacenter as a Computer* (Barroso), *Site Reliability Engineering* (Google).
- **Papers:** WAFL (Hitz, Lau, Malcolm 1994), *Ceph: A Scalable, High-Performance Distributed File System*, *The Google File System*, *Dynamo*, *f4*, *Azure Storage* (erasure coding LRC), *Haystack*.
- **Vendor docs:** Cisco MDS / Brocade configuration guides, VMware vSphere Storage guide, Red Hat Storage Administration Guide, NVIDIA GPUDirect Storage docs, MLCommons storage benchmark.
- Always verify command syntax against **your version's** documentation.

## 5. One-page cheat sheet

### Formulas
```
Throughput = IOPS × block size
QD = IOPS × latency(s)
Frontend IOPS = backend IOPS / (R% + W% × penalty)    penalty: RAID10=2, RAID5=4, RAID6=6
Rebuild time ≈ drive capacity / effective rebuild rate (e.g. 20 TB / 100 MB/s ≈ 2.3 days)
BTU/hr = W × 3.412 ; 1 ton cooling = 12,000 BTU/hr = 3.52 kW
Availability: 99.9=8.8h/y, 99.99=52.6m/y, 99.999=5.3m/y
Async WAN BW ≈ daily change × (1−reduction) / window × 1.5
Light in fibre ≈ 5 µs/km one way → ~1 ms RTT per 100 km
Checkpoint size ≈ 14–18 B × parameters
```

### Linux host
```bash
lsblk -f ; multipath -ll ; iostat -xz 1 ; fio ... ; smartctl -a /dev/sdX ; nvme smart-log /dev/nvme0n1
iscsiadm -m session -P3 ; nvme list-subsys ; systool -c fc_host -v ; nfsstat -m ; nfsiostat 1
dmesg -T | egrep -i "scsi|nvme|nfs|iscsi|multipath|I/O error" ; lsof +L1 ; df -h ; df -i
```

### ONTAP quick reference
```
cluster show ; storage failover show ; network interface show -is-home false
storage aggregate show ; volume show -fields percent-used ; volume show-space
snapmirror show -fields state,status,lag-time,healthy
qos statistics volume latency show -iterations 5
statistics show-periodic -object volume -instance <v> -counter avg_latency|total_ops
system node run -node <n> -command sysstat -x 1
event log show -severity <=warning -time >2h
lun show ; lun mapping show ; igroup show ; vserver export-policy rule show
network ping -lif-owner <svm> -lif <lif> -destination <ip> -packet-size 8972 -disallow-fragmentation true
```

### Decision shortcuts
| Need | Pick |
|---|---|
| Lowest latency DB | All-flash, FC / NVMe-oF, RAID-DP-class, local HA + sync DR if RPO 0 |
| Shared dev/home dirs | NFSv4.1/SMB3 on ONTAP, FlexVol/FlexGroup, snapshots |
| Massive scale AI | Parallel FS or FlexGroup + object tier, GDS, non-blocking fabric |
| Cold archive | Object (EC across sites), tape/immutable |
| Zero RPO whole site | MetroCluster; selective SAN: SnapMirror Active Sync |
| Ransomware protection | Immutable snapshots + ARP + isolated vault + MAV |

### Incident mantra
1. Scope & impact → 2. Health & recent changes → 3. Measure at both ends → 4. Partition the path → 5. Mitigate → 6. Verify → 7. Document & prevent.

## 6. Final readiness checklist (IC6)

- [ ] I can draw the full I/O path and WAFL write path from memory.
- [ ] I can size a system (capacity, IOPS, bandwidth, power, ports) with failure-mode headroom.
- [ ] I can explain 3 replication/DR options and choose between them with trade-offs.
- [ ] I can diagnose latency using data from host, network and array.
- [ ] I have built and broken at least one SAN, one NAS and one object/Ceph lab.
- [ ] I have practised ≥ 5 timed design mocks and ≥ 3 incident mocks.
- [ ] I can describe a fleet-operations strategy (standardisation, telemetry, staged rollout, automation).
- [ ] I can tell 3 concise stories demonstrating leadership in outages, influence and mentoring.
