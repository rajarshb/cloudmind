# 13 · NetApp ONTAP Architecture (From Zero to Internals)

> **Level:** Intermediate → IC6
> **Goal:** Understand ONTAP hardware, logical objects (cluster → node → aggregate → volume → LUN), WAFL internals (NVRAM, consistency points) and how data flows.

---

## 0. Start from zero: what is NetApp ONTAP, and how does it actually work inside?

### 0.1 What problem did NetApp solve?

In the early 1990s, sharing files between Unix servers meant running a general-purpose server with disks, slow and fragile. NetApp's founders built a **dedicated appliance** that did one job, serve files, very fast and very reliably. Its core invention was a new filesystem design, **WAFL (Write Anywhere File Layout)**, which made three hard things easy at once: **instant snapshots**, **fast writes**, and **simple RAID**. Today's **ONTAP** is the operating system that grew from it and now serves NFS, SMB, iSCSI, Fibre Channel, NVMe and S3 from the same system, on flash or disks, on-prem and in the cloud.

You should understand ONTAP in three layers, bottom to top: **how it writes data safely and quickly (WAFL)**, **how it organises storage (aggregates, volumes, SVMs)**, and **how it keeps itself available (HA pairs, clusters)**.

### 0.2 Layer 1: how a write works (this is the single most important thing to learn)

Writing to disk safely is slow: each write must be placed carefully, parity updated, etc. NetApp's trick is to **separate "being safe" from "being on disk"**:

- **RAM** (the buffer cache) is fast, but loses data in a power cut.
- **NVRAM** is a small amount of memory protected by a battery/supercapacitor so it survives a power loss. It holds a **log** (NVLOG) of every write that arrived.

```
1. Client sends: "write these 8 KB to file X".
2. ONTAP puts the data in RAM and appends a short record to the NVLOG in NVRAM.
3. It also copies that record to its HA PARTNER'S NVRAM (so a controller dying can't lose it).
4. NOW it tells the client "done."   ← the client waited only for memory, not for disks
5. In the background, every few seconds ("consistency point", CP):
      - gathers lots of buffered writes together,
      - lays them out into complete RAID stripes in free space on disk (never overwriting old data),
      - writes parity for those full stripes,
      - atomically updates the root pointer to the new tree,
      - discards the matching NVLOG entries.
```
Why this is brilliant:
- **Client latency is tiny** (memory speed): the slow disk work happens later in big efficient batches.
- **Full-stripe writes** avoid the RAID read-modify-write penalty (chapter 03): parity is computed from data already in RAM.
- **Never overwriting** gives crash safety and free snapshots (chapter 11).

**What if the power fails between step 4 and the CP?** On restart ONTAP **replays** the NVLOG into the filesystem, so every acknowledged write is recovered. NVRAM is *only read after a crash*; normally it's write-only.

**What is a "back-to-back CP"?** NVRAM is split into two halves: one fills while the other is being flushed. If clients write faster than the disks can absorb, the second half fills up before the first finishes flushing, so there's nowhere to put new writes: ONTAP must **pause clients**. You see this as write-latency spikes. Cause: disks/aggregate too slow or too full, or a burst of writes. It's the number-one ONTAP write performance symptom.

### 0.3 Layer 2: how ONTAP organises storage (an apartment-building analogy)

```
Cluster          = the whole building complex
 Node (controller) = a building manager/elevator system (the "brains")
 Aggregate         = a big warehouse of disks (pooled RAID groups) owned by one node
 Volume            = a flat/apartment carved out of the warehouse (grows/shrinks)
 LUN / file share  = rooms inside the apartment
 SVM (vserver)     = a separate tenant company that rents apartments; has its own name-space, users, network addresses
 LIF               = the tenant's mailbox/front-door address (IP or WWPN) that clients use
```

- **Disks → RAID groups → Aggregate:** ONTAP builds RAID-DP (double parity) or RAID-TEC (triple) groups from disks and combines them into an **aggregate** (now often called a "local tier"). An aggregate is just a big pool of space and IOPS.
- **Volume (FlexVol):** a flexible, resizable container carved from an aggregate. It holds files, or LUNs, or NVMe namespaces. **Snapshots, clones, dedupe, quotas, replication and QoS are applied per volume.** This is the unit you will manage most.
- **FlexGroup:** one big volume made of many "constituent" volumes spread over many nodes: for huge file systems (20 PB, billions of files).
- **SVM (Storage Virtual Machine):** a *virtual storage server* inside the cluster. It owns volumes, protocol settings (NFS/SMB/iSCSI...), users, and **LIFs**. Multiple SVMs let different departments or customers share hardware but be fully isolated.
- **LIF (Logical Interface):** a network identity (an IP address for NAS/iSCSI, a WWPN for FC) that clients connect to. NAS LIFs can *move* between ports and nodes (failover); FC LIFs cannot (SAN relies on multipath/ALUA instead).

> **Hierarchy to memorise:** Disk → RAID group → Aggregate (owned by a node) → Volume (in an SVM) → File/LUN. Clients reach it via a LIF.

### 0.4 Layer 3: how ONTAP stays available

- **HA pair:** two controllers connected to the *same* disk shelves. Each continuously mirrors its NVRAM to the other. If one dies, the survivor **takes over** its disks, replays its NVLOG, and starts serving its volumes and LIFs; clients see a short pause. When repaired, **giveback** returns the work.
- **Cluster:** several HA pairs joined by a private high-speed **cluster network**. A client can talk to *any* node's LIF; if the data lives on another node, ONTAP forwards the request over the cluster network. (Direct access is faster, so networks are designed to land clients on the node that owns the data.)
- **Non-disruptive operations:** because volumes are virtualised, ONTAP can **move a volume** to another aggregate/node while it's in use (`volume move`), migrate LIFs, relocate aggregates between HA partners, and **upgrade software node by node**, all without stopping clients. This is a major reason enterprises like it.
- **Cluster quorum:** nodes keep a few small replicated databases and vote to agree on them; an extra vote ("epsilon") breaks ties in even-sized clusters. Lose quorum and the cluster stops accepting management changes. (The "vote" principle from chapter 12.)

### 0.5 Worked example: a NAS write flowing through a two-node cluster

1. A Linux client mounts `svm1:/projects` using IP address of **LIF nfs_n1** (port e0e on **node 1**).
2. The volume `vol_projects` actually lives in an aggregate owned by **node 2**.
3. Client writes 8 KB. Node 1's NFS stack receives it, sees the data belongs to node 2, and forwards it across the **cluster interconnect** (an *indirect* path, slightly slower).
4. Node 2 stores it in RAM + NVLOG, mirrors the log to its HA partner (**node 1**, in this two-node cluster), and acknowledges.
5. Later a CP writes a full stripe to node 2's aggregate.
**Optimisation:** place the LIF on node 2 (or use pNFS/referrals) so step 3 disappears (a **direct** path).

### 0.6 The product map in plain words

| Name | What it is |
|---|---|
| **AFF** (A-series / C-series) | All-flash ONTAP systems: A = performance (NVMe), C = capacity (QLC) |
| **FAS** | Hybrid/disk ONTAP systems |
| **ASA** | All-flash SAN-only variant, simplified |
| **ONTAP Select / Cloud Volumes ONTAP** | ONTAP software running on your hypervisor or in a public cloud |
| **StorageGRID** | NetApp's S3 object store (chapter 08) |
| **E-Series** | A different, simpler high-bandwidth block product (SANtricity OS), popular for HPC |
| **Active IQ / Unified Manager** | Monitoring and health |
| **SnapMirror, SnapVault, MetroCluster, SnapLock, FlexClone, FabricPool** | Features covered in chapters 10-15 |

### 0.7 Remember-this-card

- **WAFL** never overwrites → free snapshots and safe crashes.
- **NVRAM** acknowledges writes at memory speed; the **CP** flushes in big RAID-friendly batches.
- **Aggregate → Volume → LUN/file**; **SVM** = tenant; **LIF** = address.
- **HA pair** = two controllers, one set of disks; **cluster** = many HA pairs.
- Keep aggregates under ~85-90% full: WAFL needs free space to write full stripes.

---

## 1. The NetApp portfolio (reference section)


| Family | Description |
|---|---|
| **AFF A-Series** | All-flash, NVMe, performance (A150 / A250 / A400 / A800 / A900; newer A-series generations) |
| **AFF C-Series** | All-flash **capacity** (QLC) – cost-effective flash for tier-1.5/2 |
| **FAS** | Hybrid/HDD capacity (FAS2750, FAS8300, FAS9500) |
| **ASA (All-SAN Array)** | Block-only all-flash, symmetric active-active paths, simplified for SAN |
| **ONTAP Select / Cloud Volumes ONTAP (CVO)** | Software-defined ONTAP on hypervisor / in AWS, Azure, GCP |
| **Amazon FSx for NetApp ONTAP, Azure NetApp Files, Google Cloud NetApp Volumes** | Managed cloud services |
| **StorageGRID** | Object store |
| **E-Series / EF-Series** | SANtricity OS, high-performance block/HPC (separate OS) |
| **BlueXP / Console, Active IQ, Cloud Insights → Data Infrastructure Insights** | Management, telemetry, observability |

> Product names evolve; always check the current NetApp docs and Hardware Universe (hwu.netapp.com) for exact models and limits.

## 2. Physical building blocks

```
Cluster (up to 24 nodes NAS / 12 nodes SAN – limits vary by release)
 ├─ HA pair 1:  Node A ⇄ Node B   (interconnect + NVRAM mirroring)
 │     └─ Shelves (NVMe or SAS) attached to both nodes (or internal NVMe in A-series with shared drives)
 ├─ HA pair 2:  Node C ⇄ Node D
 └─ Cluster interconnect: dedicated 10/25/100 GbE switches (redundant)
```

- **Node/controller:** CPU, DRAM, **NVRAM/NVLOG** (battery/supercap-backed memory region that journals writes), ports (FC, Ethernet, SAS).
- **HA pair:** two nodes mirror each other's NVRAM and can **takeover** (`storage failover`) each other's disks and LIFs. Non-disruptive upgrades (**ANDU**) rolling through HA pairs.
- **Cluster interconnect:** nodes talk to each other for cluster services and **indirect data access** (a LIF on node A can serve a volume owned by node B over the cluster network).
- **Shelves:** NS224 (NVMe), DS224C/DS460C (SAS). Connected in multipath HA (cabling rules: each controller has two paths).
- **Service Processor (SP) / BMC:** out-of-band console, power control, logs.

## 3. Logical objects (the vocabulary you will use daily)

![ONTAP hierarchy](assets/04-ontap-hierarchy.svg)

```
Cluster
 ├── Nodes
 │     └── Local tiers = Aggregates (RAID groups on disks / partitions)
 ├── Storage Virtual Machines (SVMs / vservers)  ← multi-tenant boundary
 │     ├── Volumes (FlexVol / FlexGroup)  ← live inside an aggregate
 │     │     ├── Qtrees / files / LUNs / NVMe namespaces
 │     │     └── Snapshots
 │     ├── LIFs (logical interfaces: IP or FC WWPN) on physical ports
 │     ├── Protocol configs: NFS, CIFS/SMB, iSCSI, FC, NVMe, S3
 │     └── Policies: export policy, snapshot policy, QoS, efficiency, firewall
 └── Networking: ports, ifgroups (LACP), VLANs, broadcast domains, failover groups, IPspaces
```

| Object | What to remember |
|---|---|
| **Aggregate (local tier)** | A pool of RAID groups owned by **one node** at a time (moves on failover/relocate). Volumes are carved from it. ADP (Advanced Drive Partitioning) shares drives across nodes (root & data partitions) |
| **FlexVol** | The standard volume. Thin or thick provisioned, resizeable (grow/shrink), up to 100 TB (ONTAP 9 limits vary) |
| **FlexGroup** | A scale-out volume made of **constituent FlexVols** spread across aggregates/nodes → single namespace up to **20 PB / 400 B files** for NAS; great for HPC/EDA/AI |
| **FlexCache** | Remote **cache volume** of an origin (global read cache/ write-around) – good for distributed teams/EDA/AI datasets |
| **SVM** | Virtual storage server with its own namespace, protocols, LIFs, users. Types: data SVM, admin SVM (cluster), node SVM, system SVM. **Root volume of SVM** holds the namespace (**junction paths**) |
| **LIF** | An IP or FC address. NAS LIFs can **migrate/failover** between ports & nodes. SAN LIFs *do not migrate*: SAN uses ALUA/multipath and **port sets** / **selective LUN mapping (SLM)** to limit reported paths |
| **Junction path** | Mount point in SVM namespace, linking volumes into a single tree (like `/vol/projects`) |
| **Qtree** | Subdirectory with quotas/security style |
| **LUN** | Block device in a volume (or an NVMe namespace) |

**Typical naming:** `svm_prod_nfs`, `aggr1_node01`, `vol_ora_data01`, `lif_nfs_node01_e0e`.

## 4. ONTAP software stack

```
Clients (NFS/SMB/iSCSI/FC/NVMe/S3)
 ├─ N-blade (network & protocol) ── SCSI-blade/ D-blade (WAFL data) ── (historical names; now "protocol stack" & "data/WAFL")
 ├─ Management plane: CLI/ System Manager (GUI) / REST API / Ansible / Terraform
 ├─ Cluster services: RDB (replicated DB) – VLDB (volume location), MGWD, VifMgr, BCOM ...
 ├─ WAFL (write-anywhere file layout)
 ├─ RAID (RAID-DP/TEC), Storage (disk/shelf)
 └─ Hardware (NVMe/SAS, NICs, HBAs)
```
- **Replicated databases (RDB):** mgmt, VLDB, VifMgr, BCOM, CRS—kept in sync via **quorum**. **Epsilon** gives one node an extra vote in even-numbered clusters. `cluster show` must report `Health: true, Eligibility: true`.
- **Direct vs indirect data path:** best performance when the LIF is on the same node that owns the volume (**direct**). Otherwise traffic crosses the cluster network (**indirect**). NFS pNFS & SMB auto-location/Referrals, ALUA optimised paths keep access direct.

## 5. WAFL internals (the heart of NetApp)

![WAFL write path](assets/05-wafl-write-path.svg)

**WAFL = Write Anywhere File Layout.** Key principles:

1. **Never overwrite in place.** All modifications are written to new free blocks; pointers are updated up the tree, leading to a new root. Old blocks remain until freed → **snapshots are free**.
2. **Writes are buffered in memory and journaled in NVRAM** (NVLOG). The host is **acknowledged once the data is in NVRAM (and mirrored to the HA partner's NVRAM)**, not when it's on disk → low latency.
3. **Consistency Point (CP):** periodically (every ~10 s, or when NVRAM half-fills) WAFL flushes the buffered updates to disk as **full RAID stripes**, atomically writes a new root, and NVRAM log from the previous CP is discarded. If the controller crashes, the log is **replayed** to recover.
   - NVRAM is divided into **two halves**: one fills while the other is being flushed (CP). If incoming writes outrun CP flush, WAFL back-pressures clients (**back-to-back CP**, "B2B" – a classic performance warning).
4. **Full-stripe writes** from free space: removes RAID-5/6 read-modify-write penalty and keeps parity cheap.
5. **Blocks are 4 KiB**, each with checksums (**block checksum + context** to detect lost/misdirected writes), verified on read. Self-healing from RAID parity.
6. **Free-space dependency:** WAFL needs contiguous free space to keep performance; at > ~85–90% aggregate full, allocation gets harder (fragmentation) and write latency rises; ~10% aggregate reserved for WAFL. **Guideline:** keep aggregates < 80–85% used on HDD, < 90% on SSD (always check current NetApp guidance).
7. **Metadata is in files** (inode file, block map files `blkmap`, `activemap`), snapshot maps tracked via **snapmap**.

```
Write path (NAS/SAN):
Client → protocol stack → WAFL buffer cache (RAM) → NVLOG write (mirrored to HA partner) → ACK to client
                                                         │
                                       every CP: allocate new blocks → build stripes → write to SSD/HDD → update root → free NVLOG half

Read path:
Client → WAFL buffer cache hit? → (miss) → Flash Cache / SSD / HDD (via RAID) → verify checksum → return; read-ahead predicts sequential reads
```

## 6. RAID & disk handling in ONTAP

- **RAID-DP** (double parity: row + diagonal; tolerates 2 failures per RAID group), **RAID-TEC** (triple parity for large HDD groups ≥ ~6 TB), **RAID4** (single parity, legacy/small).
- **ADP (root-data-data partitioning, "R-D2")**: each SSD is split into root partition + 2 data partitions, assigned to the two HA nodes, reducing parity/spare overhead on small systems. **Spare partitions**.
- **Maintenance Center:** suspect disk is moved for diagnostics; **proactive disk copy** (rapid RAID recovery) avoids a full rebuild.
- **Disk ownership:** each disk is owned by one node (software-based disk ownership). `storage disk show -ownership`.
- **Aggregate mirroring (SyncMirror):** two plexes, each on separate pools (used in MetroCluster).
- **Shared Flash Pool/Flash Cache:** read/write caches for HDD systems (Flash Pool = SSD in aggregate; Flash Cache = PCIe module).

## 7. Cluster data path examples

### NFS read with volume on node 2, client connects to LIF on node 1 (indirect):
`Client → node1 LIF → node1 protocol stack → cluster interconnect → node2 WAFL → disk → back`. Adds ~µs–hundreds of µs and consumes interconnect bandwidth. Fix: LIF placement, `network interface migrate`, NFS referrals/ pNFS / parallel NFS / SMB auto-location, **FlexGroup** with LIF per node or DNS load-balance zones.

### iSCSI LUN with ALUA:
Paths via owning node = **Active/Optimised (AO)**, via HA partner = **Active/Non-optimised (ANO)**. Host MPIO prefers AO. During takeover, paths change state and hosts re-evaluate.

## 8. Takeover / giveback (HA mechanics)

1. Node A fails → Node B detects (heartbeat via HA interconnect, mailbox disks).
2. B **takes over** A's aggregates (disks re-owned), replays A's mirrored NVRAM log, brings up A's **NAS LIFs** (failover to B's ports) and presents A's LUN paths.
3. Clients see a brief pause (NFS/SMB reconnect – SMB3 **continuously available** shares avoid disconnect).
4. When A returns → **giveback** (manual or auto); aggregates and LIFs return.
```
cluster1::> storage failover show
cluster1::> storage failover takeover -ofnode node1
cluster1::> storage failover giveback -ofnode node1
```

## 9. Licensing & feature bundles (concept)
ONTAP One (bundle covering all protocols, SnapMirror, SnapRestore, FlexClone, SnapCenter, etc.) simplified older à-la-carte licences. Check `system license show`.

## 10. Interview Q&A chain

1. **"Walk me through a write in ONTAP."** → protocol → buffer cache → NVLOG mirror to partner → ACK → CP → full-stripe write → new root → NVLOG release. Follow-up: "What happens on a power loss before the CP?" (NVRAM replay.) "What is a back-to-back CP?" (flush can't keep up; incoming writes stall).
2. **"Aggregate vs volume vs LUN?"** with ownership/HA movement.
3. **"What is an SVM and why use multiple?"** Tenancy, protocol isolation, delegated admin, namespace independence, DR via SVM-DR.
4. **"Why can a NAS LIF fail over but a FC LIF cannot?"** IP addresses can be reassigned; WWPNs identify FC ports & path state is signalled with ALUA.
5. **"What is epsilon?"** Extra quorum vote for even-sized clusters; ensures majority in a 2-node/4-node split.
6. **"FlexVol vs FlexGroup?"** Single-node limits vs distributed namespace; constituent balancing; not all features (e.g. certain SAN) supported; best for large-file/high-file-count NAS.

### Weak vs strong
| Weak | Strong |
|---|---|
| "ONTAP writes to NVRAM then disk." | "Writes are journaled in NVRAM (mirrored to the HA partner), acknowledged, then batched into a consistency point that writes full RAID stripes to new locations and atomically updates the root; NVRAM is only read on recovery." |

## Key takeaways

- Cluster → HA pairs → aggregates (owned by a node) → SVM/volumes → LUN/qtree/files, with LIFs as network endpoints.
- WAFL = copy-on-write/redirect-on-write, NVRAM journaling, consistency points, full-stripe writes, end-to-end checksums.
- Direct data path, free space headroom and CP behaviour explain most performance questions.
