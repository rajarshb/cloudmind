# 08 · Object Storage, S3 and Software-Defined Storage (Ceph)

> **Level:** Intermediate → IC6
> **Goal:** Understand object semantics, S3 API behaviour, consistency/durability design, and how distributed storage such as Ceph and NetApp StorageGRID work.

---

## 0. Start from zero: object storage, S3 and distributed storage (Ceph)

### 0.1 Why file systems stop working at huge scale

Folders are great for people, but a hierarchy has hidden costs: to find `/a/b/c/photo.jpg` you walk directories; renaming a folder touches everything below it; two writers can edit one file, so you need locks; and all of that bookkeeping lives on a few servers. When you have **billions of photos or logs**, those servers become the bottleneck.

**Object storage** drops the hard parts. There are no folders and no editing in place. You have just two ideas:

- **Object** = the data (a photo, a log file, a backup chunk) + its **metadata** (size, type, custom tags) + a unique **key** (name).
- **Bucket** = a container for objects (a top-level namespace).

You can only: **PUT** (upload a whole object), **GET** (download it, or a byte range), **DELETE**, **LIST** (by key prefix), **HEAD** (metadata). Done over plain **HTTP(S)**, so any programming language can use it.

> **Analogy: a coat-check at a theatre with 10 billion coats.** You hand over your coat and get a numbered ticket (key). To get it back you show the ticket. You can't "alter the coat while it hangs there": you'd hand in a new coat and get a new ticket (or replace the old ticket's coat). Because the attendant doesn't need to keep a tidy hierarchy, the cloakroom can grow forever, spread over many rooms.

### 0.2 "Folders" in S3 are an illusion

A key like `logs/2026/12/19/app.log` looks like a path, but it is just a **string**; the slashes are merely characters. `LIST prefix="logs/2026/"` simply asks for keys that *start with* that string. Consequences:
- There is **no rename**. "Renaming" = copy to a new key, then delete the old one (for each object).
- There is **no append / partial update**. You upload a new full object (or use **multipart upload** to send a big object in parallel pieces).
- Listing millions of keys is slow; design key names so you rarely need to.

### 0.3 How is object storage made durable? (copies and erasure coding)

Object stores run on hundreds of ordinary servers and expect some to be dead at any moment. They keep data safe by **spreading pieces across different failure domains** (disks, servers, racks, sites):

- **Replication:** keep, say, 3 full copies on 3 racks. Simple and fast. Costs 3× capacity.
- **Erasure coding (EC):** chop the object into k data pieces, compute m parity pieces (chapter 03, section 0.7), store all k+m in different places. With 8+3 you survive any 3 losses using only 1.375× capacity.

"**Eleven nines**" of durability (99.999999999%) means: store 10 million objects and statistically expect to lose one every 10,000 years. It comes from wide EC + constant background checking ("scrubbing") + fast automatic repair. *Durability* (don't lose it) is different from *availability* (can I reach it right now?).

### 0.4 How does the system find an object among a million servers? (Ceph's CRUSH)

A naive design keeps a giant central table "object → server". That table itself becomes the bottleneck and a single point of failure. Ceph's elegant answer is **CRUSH: compute the location instead of looking it up.**

```
1. Take the object name, hash it → a number → pick a "placement group" (PG), e.g. PG 7.3a
   (a PG is just a bucket of many objects that always move together)
2. Run the CRUSH algorithm with (PG number + current cluster map)
   → outputs "store on OSDs 12, 57, 301" (OSD = the daemon managing one disk)
3. The CLIENT does this calculation itself, then talks straight to those OSDs.
```
No central directory is consulted in the data path. The **cluster map** (which servers/racks exist) is small and shared. **CRUSH rules** express failure-domain policy: "choose 3 OSDs, each in a different rack." If a disk dies, the map changes, CRUSH recomputes, and the affected PGs automatically copy themselves to new homes (**recovery/backfill**).

> **Analogy:** instead of a phone book of every address in the world (huge, central), every postman knows a formula that turns any name into a street address. Anyone can compute it, no lookup needed.

### 0.5 Ceph's building blocks in plain words

![Ceph CRUSH placement](assets/18-ceph-crush.svg)

| Piece | What it is |
|---|---|
| **OSD** | One daemon per disk. Stores data, copies it to peers, repairs. |
| **MON** | A small group (3 or 5) that holds the authoritative cluster map and agrees on it by voting (quorum). |
| **MGR** | Metrics and dashboards. |
| **MDS** | Metadata server, needed only for CephFS (file) access. |
| **RGW** | The S3-compatible gateway (object). |
| **RBD** | Block devices carved out of the same cluster (for VMs/Kubernetes). |
| **Pool** | A named set of objects with one protection policy (e.g. "3 replicas" or "EC 4+2"). |

One cluster can therefore give block, file and object from the same pile of disks.

### 0.6 Consistency: S3 and the CAP idea

When data is copied to several places, a **read right after a write** might hit a copy that hasn't updated yet. Old object stores allowed that ("eventual consistency"). Today, S3 and most enterprise stores are **strongly consistent**: after a successful PUT, every GET returns the new data. The underlying choice (CAP theorem) is: during a network split, a system must choose between *staying available* and *staying consistent*; storage systems holding money-like data usually choose **consistent** and refuse writes rather than diverge.

### 0.7 Where object storage is the right (and wrong) tool

| Great for | Poor for |
|---|---|
| Backups, archives, logs, media, data lakes (Parquet), ML datasets, static website assets | Databases, VM disks, anything doing small in-place updates, low-latency (<1 ms) access |

**Tiering idea:** keep hot data on fast flash, automatically push cold data to cheap object storage (NetApp **FabricPool** does exactly this: cold blocks move to an S3 bucket, and come back on demand).

### 0.8 Reading the cluster: three Ceph states you must recognise

- `HEALTH_OK`: all PGs `active+clean`. Everything is replicated as configured.
- `HEALTH_WARN`: e.g. a disk is down (PGs `degraded`: fewer copies than wanted, but data is still served) or a disk is `nearfull` (>85%).
- `HEALTH_ERR`: serious: PGs `incomplete`/`inactive`, or a disk `full` (95%): **writes stop**. Always keep free space; recovery needs room to rebuild.

---

## 1. What object storage is (reference section)


A flat namespace of **buckets** containing **objects** (data + metadata + key). Access via **HTTP(S) REST** (S3 API is the de-facto standard). No in-place modification: you `PUT` a new version of the whole object (or use multipart).

| Aspect | File | Object |
|---|---|---|
| Namespace | Hierarchical, POSIX | Flat (prefix `a/b/c` is just part of the key) |
| Update | In-place, partial | Replace whole object (versioning keeps old) |
| Metadata | Fixed attrs | Rich, user-defined |
| Scale | 10s–100s of PB with effort | Exabytes by design |
| Latency | µs–ms | 10s of ms (first byte) |
| Consistency | Strong | S3 is **strongly consistent** (since Dec 2020) |

## 2. Core S3 concepts & API

- **Operations:** `PUT/GET/HEAD/DELETE Object`, `LIST` (paged, up to 1000/page), `Multipart Upload` (parts 5 MiB–5 GiB, up to 10,000 parts, parallel + resumable), `Copy`, `Range GET`, pre-signed URLs.
- **Versioning**, **object lock (WORM)** with governance/compliance retention & legal hold, **lifecycle rules** (transition/expire), **replication** (CRR/SRR), **event notifications**, **SSE-S3/SSE-KMS/SSE-C** encryption.
- **Access control:** IAM-style policies, bucket policies, ACLs (legacy), STS temporary credentials, access points.
- **Storage classes** (AWS): Standard, IA, One Zone-IA, Glacier tiers, Intelligent-Tiering → generalised as hot/warm/cold.
- **Tuning for performance:** parallelise (many concurrent GETs/PUTs), **spread keys** if the backend partitions by prefix, use multipart for >100 MiB, use range requests, avoid LIST-heavy designs, keep connection pools alive, retry with **exponential backoff + jitter**.

```bash
aws s3 cp bigfile s3://bucket/key --endpoint-url https://s3.corp --expected-size 10737418240
aws s3api list-objects-v2 --bucket b --prefix logs/2026/ --max-items 100
aws s3api put-bucket-versioning --bucket b --versioning-configuration Status=Enabled
rclone sync /data remote:bucket --transfers 32 --checkers 32
s3cmd / mc (MinIO client) alternatives
```

## 3. Durability, availability, consistency – the numbers

- **Durability** (probability data isn't lost): "11 nines" (99.999999999%) = on average lose 1 object per 10¹¹ per year. Achieved with **EC or replication across failure domains** + continuous scrubbing and repair.
- **Availability** (probability a request succeeds): 99.9–99.99%.
- Durability ≠ availability. A region outage = data safe but unreachable.
- **CAP/PACELC:** distributed object stores choose consistency vs availability under partition and latency vs consistency otherwise.

## 4. Ceph (the reference open SDS)

Ceph unifies **block (RBD)**, **file (CephFS)** and **object (RGW)** on one RADOS core.

### 4.1 Components
| Daemon | Role |
|---|---|
| **MON** | Cluster maps & quorum (Paxos); run 3 or 5 |
| **MGR** | Metrics, dashboard, orchestration modules |
| **OSD** | One per drive; stores objects, replicates/EC, heals, scrubs |
| **MDS** | Metadata server for CephFS |
| **RGW** | S3/Swift gateway |
| **RADOS** | Reliable Autonomic Distributed Object Store – foundation |

### 4.2 Data placement: CRUSH
Object → **placement group (PG)** by hash → PG → set of OSDs via **CRUSH** (deterministic, *no central lookup table*). The CRUSH **map** encodes the failure-domain hierarchy (osd → host → rack → row → room → dc) and rules ("3 replicas on 3 different racks").
- Pools define replication (size 3, min_size 2) or EC profile (k,m).
- **PG count** affects balance and memory; the autoscaler (`pg_autoscale_mode`) handles it.

### 4.3 Operations you should know
```bash
ceph -s                    # health, mon quorum, OSDs up/in, PG states, client IO
ceph health detail
ceph osd tree ; ceph osd df ; ceph osd pool ls detail
ceph pg dump_stuck ; ceph pg <id> query
ceph osd out 12 ; ceph osd purge 12 --yes-i-really-mean-it      # remove disk
ceph orch ps ; ceph orch device ls ; ceph orch daemon rm ...
ceph osd set noout          # during maintenance to prevent rebalance
rados bench -p testpool 60 write
rbd create pool/img --size 100G ; rbd map ... ; rbd snap create ...
```
**PG states:** `active+clean` (healthy), `degraded`, `undersized`, `peering`, `backfilling`, `recovering`, `inconsistent` (scrub error → `ceph pg repair`), `stale`, `incomplete` (data may be lost).
**Recovery tuning:** `osd_max_backfills`, `osd_recovery_max_active`, mClock scheduler profiles to balance client vs recovery I/O.

### 4.4 Ceph design rules of thumb
- Separate public (client) and cluster (replication) networks, ≥25 GbE, jumbo frames.
- Use NVMe for **BlueStore DB/WAL** with HDD OSDs; or all-NVMe for performance.
- Don't run tiny clusters with host-level failure domain = 3 hosts and EC 4+2; plan failure domains ≥ k+m.
- Keep **utilisation < 70–75%** so recovery has room (`nearfull` 85%, `full` 95% blocks writes!).
- Monitor slow ops, backfill backlog, and scrub deadlines.

## 5. NetApp StorageGRID & enterprise object

- **StorageGRID** = enterprise object store with **ILM (Information Lifecycle Management) policies**, **erasure coding or replication across sites**, S3 + Swift, object lock, cloud tiering, tenants.
- **ONTAP S3** = native S3 buckets on an ONTAP SVM (good for small/medium object workloads on existing arrays, and for FabricPool/NAS-S3 multiprotocol).
- **FabricPool**: ONTAP automatically tiers cold blocks from SSD aggregates to an **object store** (StorageGRID, S3), keeping metadata local; policies: `snapshot-only`, `auto`, `all`, `none`.

## 6. Object storage in AI/analytics

- Data lakes (Parquet/ORC) over S3 with query engines (Spark, Trino); table formats (Iceberg/Delta).
- Training datasets stored as objects, **cached** to local NVMe/parallel FS for throughput (chapter 18).
- High-performance object stores (VAST, Weka, MinIO AIStor, Cloudian, FlashBlade//S) target 100s GB/s.

## 7. Interview Q&A chain

1. **"How does Ceph find data without a lookup table?"** → CRUSH: hash→PG→OSDs; client computes placement; map changes trigger rebalancing.
2. **"Replication vs EC for object storage?"** → Capacity vs CPU/network/rebuild/small-write cost; EC for large, cold objects; replication for hot/small.
3. **"A Ceph cluster is HEALTH_WARN with 'nearfull osd'. What now?"** → Don't ignore: identify skew (`ceph osd df`), reweight/balancer, add capacity, delete data; stop growth before `full` blocks writes.
4. **"Is S3 a filesystem?"** → No: no rename (it's copy+delete), no partial writes, listing semantics, eventual-cost of directories; use S3-aware tooling.
5. **"Design a backup repository for 5 PB."** → Immutable (object lock), EC across racks/sites, capacity tiers, lifecycle, throughput for ingest windows, restore SLA, encryption/KMS, monitoring.

## Key takeaways

- Object = flat, HTTP, whole-object semantics, huge scale, rich metadata; strong consistency in modern S3.
- Ceph's CRUSH + failure domains + PGs = placement without a central index; **keep free space** for recovery.
- Enterprises combine arrays (ONTAP S3, FabricPool) with object platforms (StorageGRID) for tiering and archive.
