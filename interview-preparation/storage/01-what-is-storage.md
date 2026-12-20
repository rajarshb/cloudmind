# 01 · What Is Storage? (Zero to Mental Model)

> **Level:** Beginner → foundation for everything else
> **Goal:** After this chapter you can explain, in plain words, where data lives, how a program reaches it, and why storage is the hardest part of most infrastructure.

---

## 0. Start from zero: what is "storage" and why does it exist?

*Read this section even if you think you know it. Everything later builds on it.*

### 0.1 A computer has two kinds of memory

A computer's CPU can only work on data that sits in **RAM** (memory). RAM is very fast (about 100 nanoseconds to reach) but has two problems:

1. **It forgets everything when the power goes off.** (Volatile.)
2. **It is expensive and small.** A server may have 512 GB of RAM but need to keep 500 TB of data.

So computers have a second place to keep data: **storage**. Storage is slower (microseconds to milliseconds, which is 1,000 to 100,000 times slower than RAM) but it is **persistent** (survives power loss), **big** and **cheap per gigabyte**.

> **Analogy: a chef's kitchen.** RAM is the chopping board in front of you: tiny, but everything on it is instantly reachable. Storage is the walk-in pantry and warehouse: huge, but you must walk there and back. The whole art of storage engineering is deciding what to keep where, and making the walk to the warehouse as short, safe and parallel as possible.

### 0.2 What does a program actually get when it "reads a file"?

You write `open("report.pdf")` and `read()`. Behind that one call, at least these things happen, and each of them is a chapter in this guide:

```
1. Your program asks the operating system for bytes of "report.pdf"
2. The FILESYSTEM turns the name into "block numbers" on a disk        (chapter 04)
3. The request goes to a DISK or to a REMOTE STORAGE SYSTEM            (chapters 02, 06, 07, 13)
4. If remote, it travels over a NETWORK (FC cable, Ethernet)           (chapters 06, 07, 09)
5. The storage system finds the blocks on real media (HDD / SSD)       (chapters 02, 03, 13)
6. Data comes back along the same path; copies are cached in RAM       (chapter 05)
```

If any step is slow, your application is slow. If any step loses data, you lose data. A "storage engineer" is the person who understands, runs and fixes every step.

### 0.3 The one idea everything is built on: a disk is a long numbered list of blocks

Forget platters, chips and cables for a moment. To the operating system, **any storage device looks like a very long list of equal-sized numbered slots**:

```
 block 0   block 1   block 2   block 3   ...   block 976,773,167
 [ 4 KB ] [ 4 KB ] [ 4 KB ] [ 4 KB ]   ...   [ 4 KB ]
```

The OS can do only two real things with this list: **"read block N"** and **"write block N"**. That's it. The number is called the **LBA (Logical Block Address)**. A 500 GB disk with 512-byte sectors is simply a list of about 976 million numbered sectors.

Everything else you will learn (RAID, LUNs, filesystems, SAN, snapshots, deduplication) is a clever trick that either **builds a bigger or safer numbered list out of many smaller ones**, or **turns that numbered list into something humans can use (files)**.

### 0.4 Worked example: saving a 10 KB file

You save `notes.txt`, which is 10,000 bytes.

1. The filesystem works in **4 KB blocks** (4,096 bytes). 10,000 ÷ 4,096 = 2.44, so it needs **3 blocks** (the last one is only partly used: about 2.3 KB of wasted space, called *slack*).
2. It finds three free blocks, say blocks 8,100, 8,101 and 52,300. They need not be next to each other.
3. It writes your bytes into them.
4. It writes a small record, "notes.txt = blocks 8100, 8101, 52300, size 10,000 bytes, owner you, modified today", somewhere else on the disk. (This record is the *inode*, chapter 04.)

When you later read `notes.txt`, the OS looks up that record, learns the three block numbers, and asks the disk for them. **A file is just a name plus a list of block numbers plus some metadata.**

### 0.5 Three ways to hand storage to a computer

![Block vs file vs object](assets/17-block-file-object.svg)

The same numbered blocks can be offered to computers in three different "shapes". Which shape you choose decides what the user sees and what the server has to do:

| Shape | What the user sees | Analogy | Who is responsible for organising the blocks? |
|---|---|---|---|
| **Block** | A blank disk (e.g. a "LUN") | A **parking lot with numbered bays**. You are given the lot and the numbers; you decide who parks where | **The computer** (it puts its own filesystem on it) |
| **File** | Folders and files on a network share | A **valet service**. You give your name; the valet knows where the car is | **The storage system** (it runs the filesystem and everyone shares it) |
| **Object** | Buckets and keys, over HTTP | A **coat-check**. You hand over the coat, get a ticket (key), later present the ticket to get the same coat back | **The storage system**, at huge scale, with no folders or in-place edits |

- A **database server** wants raw bays so it can manage its own layout and get the lowest latency: **block**.
- **Fifty engineers** sharing a code directory want one set of folders they can all open: **file**.
- A **photo app with 10 billion pictures** wants cheap, endless, simple "put this, get that": **object**.

### 0.6 Why a "storage system" and not just a disk in each server?

You could put a disk inside every server. Companies tried that, and hit these problems; each one is the reason a whole branch of storage technology exists:

| Problem with disks inside servers | Solution that was invented | Chapter |
|---|---|---|
| Disks die; the server's data dies with it | **RAID, replication** | 03, 12 |
| Server A has 90% free disk, server B is full: wasted space | **Shared pools / SAN / NAS** | 06, 07 |
| Many servers need the *same* files | **File sharing (NFS/SMB)** | 07 |
| You cannot back up 1,000 servers one by one | **Snapshots + central backup** | 11 |
| Data is 100 TB and growing; one disk cannot hold it | **Scale-out, object storage** | 08 |
| A fire destroys the whole building | **Disaster recovery (second site)** | 12 |
| Buying capacity for the worst case wastes money | **Thin provisioning, dedupe, compression** | 10 |
| Every team does it differently | **A managed storage service (e.g. NetApp ONTAP)** | 13-17 |

So: **a storage system is a shared, protected, efficient, manageable pool of blocks (and files and objects) that many computers rent from.**

### 0.7 The five things you trade off

Every design decision in this guide is a choice between these five. You can never maximise all of them, so good engineers always ask "which two matter most here?":

1. **Performance** (how fast): latency, IOPS, throughput.
2. **Durability** (will the data still exist?): surviving disk, server, site failures.
3. **Availability** (can I reach it right now?): uptime.
4. **Consistency** (do I read what was last written?).
5. **Cost**: money, power, space, people.

> **Example:** keeping 3 full copies in 3 buildings gives top durability and availability but triples the cost. Keeping 1 copy on cheap disks is cheap but one failure ends the company. The "right" answer depends on what the data is worth.

### 0.8 A map of the rest of the guide

```
Chapters 01-05: What storage IS (media, RAID, filesystems, performance)
Chapters 06-09: How storage is CONNECTED and HOUSED (SAN, NAS, object, data center)
Chapters 10-12: How storage is made EFFICIENT and PROTECTED (thin, dedupe, snapshots, DR)
Chapters 13-17: A real product in depth: NetApp ONTAP
Chapters 18-20: Special workloads (AI), running it day-to-day, fixing it when broken
Chapters 21-23: Practising for interviews and becoming a master
```

---

## 1. Why storage is special (the reference section)


Compute is **stateless-friendly**: if a server dies you start another. Storage holds **state**: if it is lost or corrupted, you cannot "just restart" it. That one fact drives almost every storage design decision:

- **Durability** – data must survive failures (disk, node, rack, site).
- **Availability** – data must be reachable when needed.
- **Consistency** – every reader must see the data the writer wrote (or a well-defined older version).
- **Performance** – latency, IOPS and throughput must match the workload.
- **Cost** – $/GB, $/IOPS, power, rack space, licences, people.

You can almost never maximise all five. **Storage engineering is the art of choosing trade-offs on purpose.**

## 2. The three ways to present storage

| Type | You see | Unit of access | Typical protocols | Examples |
|---|---|---|---|---|
| **Block** | A raw disk (LUN / volume) | Fixed-size blocks (512 B / 4 KiB) by address (LBA) | FC, iSCSI, NVMe-oF, SAS, SATA, NVMe | SAN arrays, EBS, local disks |
| **File** | A shared filesystem tree | Files & directories, by path | NFS, SMB/CIFS | NetApp NAS, Isilon/PowerScale, EFS |
| **Object** | A flat bucket of objects + metadata | Whole object by key (HTTP) | S3, Swift | S3, Ceph RGW, StorageGRID, MinIO |

**Rule of thumb**

- Databases, VMs, boot disks → **block** (low latency, host owns the filesystem).
- Home dirs, shared code, EDA/media projects, containers needing RWX → **file**.
- Backups, logs, data lakes, ML datasets, archives, static assets → **object**.

A unified array (NetApp ONTAP is the classic example) can serve **all three** from one system.

## 3. The I/O path (read this slowly)

![I/O path from application to media](assets/01-io-path.svg)

```
Application
   │  read()/write()               ← syscall (file API)
Filesystem (ext4/XFS/NTFS/VMFS)    ← maps files → blocks, caches in RAM (page cache)
Volume manager / device-mapper     ← LVM, multipath, RAID (software)
Block layer + I/O scheduler        ← queues, merges, splits requests
Driver (SCSI / NVMe)               ← talks the protocol
HBA / NIC (FC / Ethernet / PCIe)   ← puts it on the wire
Fabric (FC switch / Ethernet)      ← zoning / VLAN / routing
Storage controller (target)        ← ports, cache, RAID/erasure, dedupe, snapshots
Back-end (SAS/NVMe shelves)        ← the actual media: HDD / SSD / NVMe
```

> **IC6 habit:** when something is slow, you walk this list *top-down and bottom-up* and ask "which layer's latency is missing from my numbers?" See chapters 05 and 20.

## 4. Vocabulary every storage person must know cold

| Term | Meaning |
|---|---|
| **LBA** | Logical Block Address – the "page number" of a block on a device |
| **LUN** | Logical Unit Number – a block volume presented to a host by an array |
| **Initiator / Target** | Initiator = the host (client). Target = the array (server). SCSI/NVMe terms |
| **IOPS** | I/O operations per second (count) |
| **Throughput / bandwidth** | MB/s or GB/s (size × IOPS) |
| **Latency** | Time for one I/O, usually milliseconds (ms) or microseconds (µs) |
| **Queue depth (QD)** | Number of I/Os outstanding at once |
| **Controller / Head** | The compute part of an array (CPU, RAM, ports, software) |
| **Shelf / Enclosure / DAE** | Box of drives attached to controllers |
| **Cache / NVRAM** | Fast memory in the controller that acknowledges writes before hitting disk |
| **Snapshot** | Point-in-time, read-only view of data, usually metadata-only |
| **Clone** | Writable copy that shares blocks with its parent until changed |
| **Thin provisioning** | Promise more capacity than physically exists; allocate on write |
| **Dedupe / Compression** | Space-saving techniques |
| **RPO** | Recovery Point Objective – how much data you may lose (time) |
| **RTO** | Recovery Time Objective – how long you may be down |
| **Failure domain** | Set of things that fail together (disk, shelf, node, rack, room, site) |
| **Scale-up / Scale-out** | Bigger box vs more boxes |
| **Rebuild** | Recreating lost data on a replacement drive |

## 5. Latency numbers (memorise the orders of magnitude)

| Operation | Approx. time |
|---|---|
| CPU L1 cache | ~1 ns |
| DRAM access | ~100 ns |
| NVMe SSD read (4K, local) | 70–150 µs |
| SATA SSD read | 100–250 µs |
| 15K RPM HDD random read | ~5–8 ms |
| 7.2K RPM NL-SAS random read | ~10–15 ms |
| Network round trip, same rack | ~20–100 µs |
| Array write ack (NVRAM, FC) | 0.2–1 ms |
| Cross-site sync replication (100 km) | +1 ms (fibre ≈ 5 µs/km each way) |
| Spinning-disk "seek + rotate" | ms – this is *the* reason HDDs are slow for random I/O |

**Takeaway:** a spinning disk is ~100,000× slower than RAM for random access, which is why *every* storage system is, at heart, a **caching and layout** exercise.

## 6. Capacity units (avoid a classic interview trap)

- Vendors sell **decimal** (TB = 10¹² bytes); operating systems often show **binary** (TiB = 2⁴⁰ bytes). 1 TB ≈ 0.909 TiB.
- **Raw** capacity ≠ **usable** ≠ **effective** capacity:
  - *Raw* – sum of all drive sizes.
  - *Usable* – after RAID/erasure parity, spares, filesystem/aggregate reserve (WAFL reserves ~10%).
  - *Effective* – usable × data-reduction ratio (dedupe/compression). Vendors quote this; always ask "guaranteed or typical?"

## 7. Workload thinking (the skill that separates levels)

Always characterise a workload before choosing storage:

| Dimension | Questions |
|---|---|
| **Access pattern** | Random vs sequential? Read vs write ratio? |
| **I/O size** | 4 K (OLTP), 64 K–1 M (analytics/backup), 1 M+ (HPC/AI) |
| **Concurrency** | One thread or thousands? Queue depth? |
| **Latency target** | p50 vs p99/p99.9 – tails matter |
| **Working set** | Does hot data fit in cache/flash? |
| **Growth & retention** | GB/day growth, snapshot count, legal hold |
| **Availability need** | RPO/RTO, number of sites |

Example: *OLTP database* = 8 K random, 70/30 read/write, latency-sensitive (<1 ms) → all-flash block, FC/NVMe-oF. *Backup target* = large sequential writes → capacity-optimised HDD/object, dedupe.

## 8. A short history so the vocabulary makes sense

1. **DAS** (Direct-Attached Storage): disks inside/beside the server. Simple, but stranded capacity.
2. **NAS** (1990s): share files over the network (NFS/SMB). NetApp's original product.
3. **SAN**: dedicated network (Fibre Channel) presenting block LUNs to many hosts.
4. **Unified storage**: one array serves NAS + SAN.
5. **Flash** (2010s): SSDs make IOPS cheap; the bottleneck shifts to controllers and networks.
6. **NVMe / NVMe-oF** and **scale-out / software-defined** (Ceph, vSAN, object).
7. **Cloud + hybrid**: object storage as default; on-prem arrays integrate with cloud tiering/DR.
8. **AI era**: GPU-fed, multi-TB/s parallel filesystems, GPUDirect Storage.

---

## Interview Q&A chain (practice out loud)

1. **"Explain block vs file vs object."**
   → *Follow-up:* "Which would you give a PostgreSQL primary and why?"
   → *Follow-up:* "Can a database run on NFS? Under what conditions?" (Yes, e.g. Oracle dNFS/NetApp; needs hard mounts, correct locking/`sync` semantics, tuned TCP, and understanding of failure behaviour.)
2. **"What is the difference between IOPS and throughput?"**
   → *Follow-up:* "An array shows 100 K IOPS and 800 MB/s. What is the average I/O size?" (800 MB/s ÷ 100 K = 8 KB.)
3. **"What does raw vs usable vs effective capacity mean?"**

### Weak vs strong answer

| Weak (IC3–IC4) | Strong (IC5–IC6) |
|---|---|
| "Block is faster than file." | "They expose different abstractions. Block gives the host control and the lowest protocol overhead; file moves metadata/locking to the server so many clients can share. Performance depends on the workload and the implementation, not the label." |
| "We need more IOPS." | "Which I/O size, read/write mix and latency target? IOPS without a size and a latency is meaningless." |

## Key takeaways

- Storage is about **state**, so durability and recovery dominate design.
- **Block / file / object** are *interfaces*, not product tiers.
- Memorise the I/O path and the latency orders of magnitude; every troubleshooting story uses them.
- Always characterise the workload (pattern, size, concurrency, latency, working set) first.
