# 10 · Space Efficiency: Thin Provisioning, Dedupe, Compression, Tiering

> **Level:** Intermediate → IC6
> **Goal:** Know each efficiency technique, its cost, how to size with it safely, and how it fails.

---

## 0. Start from zero: how can a system store more than it physically has?

Storage is expensive, and most of the space people *ask for* is never actually used or contains repeated data. "Efficiency" features exploit this. Each is a simple idea; learn the idea first.

### 0.1 Thin provisioning: sell more seats than the plane has (carefully)

**Thick** provisioning: you ask for a 1 TB volume, the array immediately reserves 1 TB of real disk, even if you store 50 GB. **Thin** provisioning: the array tells the server "you have 1 TB" but only consumes real disk for the data actually written.

> **Analogy: airline overbooking / a hotel selling 120 rooms for 100 because 20% cancel.** It works because not everybody shows up at once. In storage, not every volume fills up at once.

**Worked example.** 10 teams each request 10 TB (100 TB promised). They each use 3 TB (30 TB actual). Thick: you must buy 100 TB. Thin: you buy ~40 TB (30 TB + headroom). You've saved 60 TB.

**The danger (and the reason monitoring is mandatory):** if all teams grow at once and the real pool runs out, *every* thin volume suddenly has no space to write, even though each volume "looks" half empty. Writes fail, databases crash. Protect yourself with:
- Alerts on **physical pool used** (not volume used) at 70/80/90%.
- Automatic volume **auto-grow** and old-snapshot **auto-delete**.
- A rule such as "promised ≤ 2× physical".
- **Space reclamation:** when the server deletes a file, the array doesn't know the blocks are free unless the server tells it with **UNMAP/TRIM** (run `fstrim` regularly).

### 0.2 Deduplication: keep one copy of identical data

Many files and VMs contain identical blocks (the same OS files in 500 virtual machines). **Dedupe** stores one copy and makes the others point to it.

How it works, step by step:
```
1. Cut incoming data into blocks (e.g. 4 KB).
2. For each block, compute a FINGERPRINT (a short hash, e.g. 8 bytes from the 4 KB).
3. Look it up in an index of fingerprints already stored.
   • Found?    (same fingerprint) → verify the blocks really match → store only a pointer.
   • Not found? → store the block, add its fingerprint to the index.
```
**Worked example.** 100 VMs, each with a 20 GB OS disk that is 90% identical: raw 2,000 GB; after dedupe ≈ 20 GB (one OS) + 100 × 2 GB (unique parts) = 220 GB, a **9:1** reduction.

Types: **inline** (before writing, saves flash wear, uses CPU on the write path) vs **post-process** (scheduled later, no write latency cost). Some data (encrypted, already compressed, many databases) has almost no duplicates, so ratios vary wildly: VDI/VMs 5-20:1, databases 1.2-2:1, encrypted ~1:1. Always ask "what ratio on *my* data?"

### 0.3 Compression: shorten the data

Like zipping a file, but transparently and per block. Repetitive data (text, logs, tables) compresses 2-4:1; photos, video and encrypted data barely compress. It uses CPU, so fast algorithms (LZ4, ZSTD) are chosen. **Compaction** (NetApp) packs several partially-filled 4 KB blocks into one.

**Important order:** dedupe and compress **before** encrypting. Encrypted data looks random and neither works on it. Array-level encryption (which happens after data reduction) keeps both benefits.

### 0.4 Clones: instant copies that share blocks

A **clone** is a writable copy of a volume that initially shares *all* its blocks with the original. It costs almost nothing until you change something; only the changed blocks use new space. Developers can clone a 10 TB production database in seconds for testing. (Mechanism: chapter 11, section 0.)

### 0.5 Tiering and caching: right data on the right media

**Cache** = a *copy* of hot data on faster media; if lost, nothing is lost. **Tier** = the *only* copy is moved to cheaper/faster media by policy.

> **Analogy:** your desk (cache), the filing cabinet (SSD), the basement archive (HDD or object storage). You keep what you use daily on your desk, but the authoritative copy is in the cabinet.

NetApp's **FabricPool** keeps hot blocks on SSD and moves **cold blocks (not read for ~31 days, or snapshot-only data) to an S3 object store**, leaving a pointer; if you read it later it is fetched back. This can cut flash cost massively for data that is "written once, rarely read".

### 0.6 The capacity ladder: raw → usable → effective

![Capacity ladder](assets/21-capacity-ladder.svg)

```
RAW         = sum of drive sizes                      (24 × 3.84 TB = 92 TB)
 − RAID parity, spare drives, formatting, filesystem reserve
USABLE      ≈ 65 TB
 × data reduction (dedupe × compression × compaction), e.g. 3:1
EFFECTIVE   ≈ 195 TB
```
A salesperson quotes **effective**; the physical reality is **usable**. If your data doesn't reduce as promised, you run out of usable capacity first. That's why vendors offer "efficiency guarantees" and why you must test with your own data.

### 0.7 Why deleting a file might not free space

Snapshots (chapter 11) keep old blocks alive. Dedupe means one physical block can be referenced by 50 files, so deleting one file frees nothing. Clones reference their parent's blocks. So "I deleted 1 TB but free space didn't change" is usually **snapshots**, not a bug; look at what the snapshots hold.

### 0.8 Summary: what each feature buys and costs

| Feature | Buys | Costs / risk |
|---|---|---|
| Thin provisioning | No stranded space | Overcommit → sudden full |
| Dedupe | Big savings with duplicate data | CPU, metadata, shared-block risk |
| Compression | Savings on compressible data | CPU |
| Clones | Instant copies | Dependency on parent snapshot |
| Tiering | Cheap capacity for cold data | Latency on cold read; bandwidth to object store |

---

## 1. Thin provisioning (reference section)


Present a LUN/volume of size *S* to the host; allocate physical blocks only when written.

- **Pros:** no stranded capacity; fast provisioning; supports **overcommit** (sum of provisioned > physical).
- **Risk:** **out-of-space on the array** while hosts believe they have space → LUNs go offline / volumes read-only. Mitigations:
  - Alerts at 70/80/90% **physical** pool usage; automated growth (autosize) and **auto-delete** of old snapshots.
  - Enforce an overcommit policy (e.g. ≤ 2:1) and track **growth rate**.
  - Space reclamation: **UNMAP/TRIM** from host (`fstrim`, VMware automatic UNMAP, Windows `Optimize-Volume -ReTrim`) so deleted blocks return to the array.
- **Thick (eager/lazy zeroed):** guarantees space; ONTAP "space guarantee: volume" reserves aggregate space.

## 2. Data reduction pipeline

```
Host write → [zero detect / pattern removal] → [inline dedupe] → [inline compression/compaction] → NVRAM ack → disk
                                    ↳ post-process (background) dedupe/compression/compaction on existing data
```

### 2.1 Deduplication
Identify identical blocks via a **fingerprint (hash, e.g. SHA/ CRC + byte compare)** and store one copy; others are pointers.

| Type | Notes |
|---|---|
| **Inline** | Before write; saves flash wear; costs CPU/latency |
| **Post-process** | Scheduled; no write-path latency; needs temporary space |
| **Block-level, fixed 4 KiB (ONTAP)** | Aligned blocks only; ONTAP also has **cross-volume inline dedupe** (aggregate-level, ONTAP 9.x) |
| **Variable-length chunking** | Backup appliances (Data Domain) – higher ratios on shifted data |
| **Source vs target dedupe** | Where hashing happens: client side saves bandwidth |

Typical ratios: VDI/OS images 8–20:1; VM mixed 2–4:1; databases 1.2–2:1 (poor); encrypted or already-compressed data ~1:1; backups 10–20:1.

**Costs/risks:** hash index memory, CPU, metadata overhead; *blast radius*: a corrupt shared block affects many files (hence end-to-end checksums); deleting data may free little space (blocks still referenced by snapshots/other copies).

### 2.2 Compression
- **Adaptive (ONTAP):** compress 8 KiB groups; **secondary** (32 KiB) for cold data.
- LZ4/ZSTD style; ~1.3–2:1 typical on text/DB; ~1:1 media.
- **Compaction (ONTAP):** pack multiple small I/Os (<4 KiB) into one 4 KiB block.
- **Encryption interacts:** encrypt **after** dedupe/compress (array-level); host-side encrypted data won't reduce.

### 2.3 Cloning (FlexClone, thin clones)
Writable copy shares blocks with parent snapshot; consumes space only for changed blocks. Perfect for dev/test, VDI, database refresh, CI. Risk: clone dependency (can't delete parent snapshot) → use **split** when long-lived.

### 2.4 Quotas & capacity guarantees
User/group/tree quotas (ONTAP `volume quota`), **qtrees**, project quotas, autosize, thin guarantees `none/volume`, **snapshot reserve** (a % of volume for snapshots; irrelevant for space actually, but impacts `df` display).

## 3. Tiering and caching

| Technique | Granularity | Examples |
|---|---|---|
| **Cache (read/write)** | Copy of hot blocks | ONTAP Flash Cache/PAM, Flash Pool (SSD cache for HDD aggregate), host-side caches (dm-cache, bcache) |
| **Tiering** | Moves data between tiers | **FabricPool** (SSD → object), EMC FAST, Hybrid arrays, ILM policies |
| **Lifecycle/Archive** | Policy by age | S3 lifecycle to Glacier/tape |

- **Cache** = copy (fast to warm and evict, no durability role). **Tier** = single authoritative copy that moves.
- **FabricPool policies:** `none` (keep local), `snapshot-only` (cold snapshot blocks), `auto` (cold user data after cooling days), `all` (everything to cloud except metadata – DR targets/secondary).
- **Cooling period:** minimum days before blocks are eligible (default 31 d for auto, 2 d snapshot-only). Reads of cloud blocks are **promoted** on random reads (auto).
- Design caveats: **egress cost and latency** when cold data becomes hot; network bandwidth to object store; bucket durability & retention.

## 4. Capacity math (effective capacity)

```
Raw           = Σ drive sizes
Right-sizing  ≈ −(5–10%) drive overhead (sector formatting)
After parity  = Raw × (data drives / (data + parity)) per RAID group
After spares/reserve (aggregate: ~10% WAFL reserve) = Usable
Effective     = Usable × (dedupe × compression × compaction ratio) − snapshot overhead
```
Example: 24 × 3.84 TB SSD in ONTAP ADP RAID-DP: raw 92 TB → ~65 TiB usable (after parity, spare, right-size, WAFL reserve) → with 3:1 reduction ≈ 195 TiB effective. **Always ask for a guarantee** (e.g. NetApp Storage Efficiency Guarantee), and verify with the **sizing tool** (NetApp System Performance Modeler/Active IQ sizer).

## 5. Snapshot space accounting (gotcha)

A snapshot costs nothing at creation. Space = **blocks changed since the snapshot**. Delete a big file protected by snapshots → **space does not free until the snapshots are deleted**. A churning workload (DB rewrites, VM swap files, backups landing on the same volume) can fill the volume through snapshots. Check: `snapshot show -space`, `volume show-space`, and identify the largest snapshot "reclaimable" space.

## 6. Measuring in ONTAP
```
cluster1::> volume efficiency show -volume vol1 -fields state,policy,progress
cluster1::> volume efficiency start -volume vol1 -scan-old-data true
cluster1::> volume show -volume vol1 -fields size,used,available,percent-used,dedupe-space-saved,compression-space-saved
cluster1::> storage aggregate show-efficiency -aggregate aggr1 -details
cluster1::> volume snapshot show -volume vol1 -fields size,create-time
```

## 7. Interview Q&A chain

1. **"Thin provisioning risks and controls?"** → Overcommit, out-of-space cascades, alerting, autogrow/autodelete, UNMAP, growth forecasting.
2. **"Inline vs post-process dedupe?"** → Latency/CPU vs flash wear; flash arrays do inline; HDD systems often post.
3. **"Why doesn't deleting 1 TB free 1 TB?"** → Snapshots/clones/dedupe references; check `volume show-space`; delete/expire snapshots, check clone parents.
4. **"Cache vs tier?"** → Copy vs move; durability implications; warm-up behaviour; metadata handling.
5. **"Customer says 'your 5:1 ratio promise isn't met'."** → Data types (encrypted/compressed), clone/snapshot accounting, what ratio includes (logical vs physical, snapshots counted?), Active IQ data, SEG terms.

## Key takeaways

- Efficiency features trade CPU/metadata for capacity; they **depend on data type**.
- Thin provisioning needs **monitoring + automation** or it becomes an outage generator.
- Snapshots and clones reference blocks – "delete" doesn't always mean "free".
