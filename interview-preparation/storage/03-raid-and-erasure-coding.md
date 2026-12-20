# 03 · RAID, Parity and Erasure Coding

> **Level:** Beginner → Advanced
> **Goal:** Know exactly how each protection scheme lays out data, what it costs in capacity/IOPS, and how it fails.

---

## 0. Start from zero: why RAID exists and how parity really works

### 0.1 The problem: disks die, and big systems have many disks

A single drive has roughly a 1-3% chance of failing in a given year. That sounds safe. But a mid-size storage system has **1,000 drives**, so you should *expect* 10-30 failures a year, one every 2-3 weeks. If one failed drive meant lost data, every storage system would lose data constantly.

**RAID** (Redundant Array of Independent Disks) solves this: *spread data across several disks together with extra information, so any one (or two) disk can die and nothing is lost.* There are only **three basic ideas**, and every RAID level is a mix of them.

### 0.2 Idea 1, Striping: split the work to go faster (RAID 0)

![RAID layouts](assets/16-raid-layouts.svg)

Imagine reading a 4-page document. One person reads 4 pages in 4 minutes. Four people each read one page and finish in 1 minute. Striping does that to disks: cut data into **chunks** and write chunk 1 to disk A, chunk 2 to disk B, chunk 3 to disk C, and so on, round-robin.

```
Data:   [c1][c2][c3][c4][c5][c6]
Disk A: c1   c4
Disk B: c2   c5
Disk C: c3   c6          Read all six chunks: each disk reads 2 → ~3× faster
```

Cost: **no protection at all.** If Disk B dies, you lost c2 and c5, and a file made of chunks from all disks is now useless. RAID 0 is *faster but less safe than one disk* (three disks can fail instead of one).

### 0.3 Idea 2, Mirroring: keep a full copy (RAID 1)

Write the same data to two disks. If one dies, the other has everything. Simple, fast reads, easy rebuild. Cost: **half your capacity is "wasted"** on the copy. RAID 10 = mirror pairs, striped together (speed + safety, 50% capacity).

### 0.4 Idea 3, Parity: protect many disks with *one* extra disk (RAID 5/6)

Mirroring is expensive. Is there a cheaper way to survive a failure? Yes: **parity**, which uses a mathematical trick called **XOR** (written ⊕).

**XOR in one line:** compare two bits; the result is 1 if they are different, 0 if they are the same.

| A | B | A ⊕ B |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The magic property: **XOR is its own undo.** If `P = A ⊕ B ⊕ C`, then `A = P ⊕ B ⊕ C`. Any one missing value can be recomputed from all the others.

**Worked example.** Three data disks hold these 4-bit values:

```
D1 = 1010
D2 = 0110
D3 = 0011
```
The parity disk stores their XOR:
```
D1 ⊕ D2 = 1010 ⊕ 0110 = 1100
1100 ⊕ D3 = 1100 ⊕ 0011 = 1111      →  P = 1111
```
**Disk D2 dies.** Recompute it from the survivors:
```
D2 = D1 ⊕ D3 ⊕ P = 1010 ⊕ 0011 ⊕ 1111
   = 1001 ⊕ 1111 = 0110     ✓  (exactly the lost value)
```
**One extra disk protects any number of data disks against a single failure.** With 4 data disks + 1 parity (RAID 5), you use 5 disks to store 4 disks' worth of data: **80% usable** instead of mirroring's 50%.

In real RAID 5 the parity isn't on one dedicated disk (that disk would be a bottleneck); it **rotates** across all disks, stripe by stripe:

```
            Disk1  Disk2  Disk3  Disk4
Stripe 1:    D      D      D      P
Stripe 2:    D      D      P      D
Stripe 3:    D      P      D      D
Stripe 4:    P      D      D      D
```

**RAID 6** keeps two different parities (P and Q, with Q using more advanced maths), so **any two** disks can fail. It costs two disks of capacity but is the safe default for big drives.

![XOR parity example](assets/12-xor-parity.svg)

### 0.5 Why writes are slower on parity RAID (the "write penalty"), step by step

Suppose you change **one** small block, D1, on a RAID 5 stripe. The parity P must be updated, or it would lie. The controller does not want to read every data disk to recompute P, so it uses a shortcut: *new P = old P ⊕ old D1 ⊕ new D1.* That needs:

1. **Read** old D1 (to know what is being changed)
2. **Read** old P
3. Compute new P
4. **Write** new D1
5. **Write** new P

One small write became **4 disk operations** (2 reads + 2 writes). For RAID 6 it is **6**; for mirroring, **2**. This is the "RAID write penalty", and it is why databases with many small random writes prefer RAID 10, while sequential and read-heavy loads are fine on RAID 5/6.

> Smart systems (like NetApp's WAFL, chapter 13) escape the penalty by **collecting many writes in memory and writing a complete stripe at once**. A full stripe means parity is computed from data already in memory, with no reads required.

### 0.6 What happens when a disk fails (the rebuild)

1. A disk fails. The group is now **degraded**: it still works, but reads of data from the dead disk are *computed on the fly* from the others (slower), and there is **no protection left** (RAID 5) until the repair is done.
2. A spare disk is brought in. The system reads **every** surviving disk completely and recomputes the dead disk's contents onto the spare. This is the **rebuild**.
3. After the rebuild the group is healthy again.

Why big drives make this scary: rebuilding a 20 TB drive at ~100 MB/s takes `20,000,000 MB ÷ 100 MB/s = 200,000 s ≈ 2.3 days`, during which a second failure, or a single unreadable sector on any survivor, can destroy RAID 5 data. That is why large pools use **RAID 6 (two parities) or triple parity**, and why modern systems spread the rebuild across *all* disks (**declustered RAID**) so it finishes in hours.

### 0.7 Erasure coding: RAID 6 generalised (an intuition)

Parity says "one extra piece rescues one lost piece". **Erasure coding (EC)** generalises it: split data into **k** pieces, compute **m** extra pieces, store all k+m on different disks/servers/racks. **Any k of the k+m pieces can rebuild everything.**

> **Intuition with a line.** Two points define a straight line. Suppose your "data" is the two numbers that describe a line (k = 2). Instead of storing 2 points, store 3 points on the line (k+m = 3, m = 1). Lose any one point? The other two still tell you the line, so you can recompute the lost point. Real EC uses polynomials (Reed-Solomon codes): k points define a degree-(k-1) polynomial, and you store k+m points on it.

| Scheme | Extra storage | Failures survived |
|---|---|---|
| 3 full copies | +200% | 2 |
| EC 4+2 | +50% | 2 |
| EC 8+3 | +37.5% | 3 |

Same safety as copies, far less capacity. The price: more CPU, and rebuilding means reading from k places over the network.

### 0.8 The most important sentence in this chapter

> **RAID protects against a disk failing. It does not protect against deleting a file, a virus, a bug, a fire, or two failures at once. RAID is not backup.**

Failure thinking goes in "**failure domains**": disk → shelf → server → rack → room → building → region. Each protective technique protects against failures *up to* some level; chapters 11-12 cover the higher levels.

---

## 1. Why RAID exists (reference section)


A single disk fails (annual failure rate ~1–3%). With 1,000 disks, expect **10–30 failures a year**. RAID combines drives to survive failures, and (sometimes) to be faster.

## 2. The building blocks

- **Striping** – split data across drives for parallel performance (RAID 0).
- **Mirroring** – full copies (RAID 1).
- **Parity** – compute redundancy information (XOR) to rebuild a lost chunk.
- **Stripe unit / chunk** – amount written to one drive before moving to the next.
- **Stripe / full stripe** – one chunk from every data drive plus parity.

## 3. RAID levels

| Level | Layout | Fault tolerance | Usable capacity | Write penalty | Notes |
|---|---|---|---|---|---|
| **RAID 0** | Stripe | None | 100% | 1 | Any drive loss = data loss. Scratch only |
| **RAID 1** | Mirror | 1 drive per pair | 50% | 2 | Simple, fast reads |
| **RAID 10** | Stripe of mirrors | 1 per mirror (up to N/2 if lucky) | 50% | 2 | Best for random writes/DBs |
| **RAID 5** | Stripe + single parity | 1 drive | (N−1)/N | **4** | Rebuild risk on large HDDs |
| **RAID 6** | Stripe + double parity | 2 drives | (N−2)/N | **6** | Default for big HDD pools |
| **RAID-DP (NetApp)** | Row + diagonal parity | 2 drives | (N−2)/N | low (WAFL) | See chapter 13 |
| **RAID-TEC (NetApp)** | Triple parity | 3 drives | (N−3)/N | low | For large HDD RAID groups |
| **RAID 50/60** | Stripe of RAID 5/6 sets | per set | varies | varies | Large pools |

### 3.1 The RAID 5 write penalty (classic interview question)

![RAID 5 read-modify-write](assets/02-raid5-write-penalty.svg)

Small random write to RAID 5 requires **read-modify-write**:

1. Read old data block
2. Read old parity block
3. Compute new parity = old parity XOR old data XOR new data
4. Write new data
5. Write new parity

= **2 reads + 2 writes = 4 I/Os** for one logical write. RAID 6 = **6**. RAID 10 = **2**.

**Usable IOPS formula** (backend):

```
Frontend IOPS = (Backend IOPS) / (read% + write% × write_penalty)
```

Example: 24 × 10K SAS (125 IOPS each) = 3,000 backend IOPS. Workload 70% read / 30% write on RAID 5:
`3000 / (0.7 + 0.3×4) = 3000 / 1.9 ≈ 1,579` frontend IOPS. The same on RAID 10: `3000 / (0.7 + 0.3×2) = 2,308`.

> **Interview insight:** Arrays that write **full stripes** (ONTAP WAFL, many log-structured systems) avoid read-modify-write, so the textbook penalty largely disappears.

### 3.2 The write hole

If power fails between writing data and parity, the stripe is inconsistent and nobody knows which is right. Fixes: **battery/supercap-backed cache or NVRAM**, journaling (e.g. Linux md bitmap/journal), or **copy-on-write full-stripe writes** (WAFL, ZFS RAID-Z).

### 3.3 Rebuild: the real risk

- Rebuilding a 20 TB HDD at ~100 MB/s foreground-throttled takes **days**. During that window the group is *degraded*: another failure (RAID 5) = data loss; reads of every surviving drive may trigger a **URE** (unrecoverable read error).
- Probability sketch: reading 100 TB at a UBER of 1 in 10¹⁵ bits → ~0.8 expected UREs. This is why **RAID 5 is considered unsafe for large HDDs** and RAID 6/triple parity or declustering is used.
- Rebuild also **hurts performance** for everyone on that group.

### 3.4 Mitigations

- **Hot spares** and **distributed/declustered RAID** (spare capacity spread across all drives; every drive helps rebuild → minutes/hours not days). Examples: Dell PowerStore/Unity DRP, IBM DRAID, NetApp ADP spreads partitions.
- **Proactive drive replacement** (predictive failure, "maintenance centre" in ONTAP copies a suspect disk before failing it).
- **Scrubbing:** background reads to find latent sector errors before a rebuild needs them.
- **End-to-end checksums** to catch silent corruption (bit rot, misdirected/lost writes).

## 4. Erasure coding (EC)

RAID 6 is a special case of **Reed–Solomon erasure coding**: **k** data chunks + **m** parity chunks; any **k** of the **k+m** chunks can reconstruct data. It tolerates loss of **any m** chunks.

| Scheme | Overhead | Tolerates | Use |
|---|---|---|---|
| 3× replication | 200% extra | 2 copies lost | Hot data, simple, fast |
| EC 4+2 | 50% extra | 2 failures | Object/Ceph, small clusters |
| EC 8+3 | 37.5% extra | 3 failures | Large object stores |
| EC 10+4 / 17+3 | 40% / ~18% | 4 / 3 failures | Hyperscale archive |

**Trade-offs:** EC saves capacity but costs **CPU, network (reads touch k nodes), and rebuild/repair traffic**, and small writes are expensive. **Locally repairable codes (LRC)** reduce repair cost (e.g. Azure).

## 5. Failure domains

RAID/EC protects against *drive* failure. Higher-level protection needs placement across **failure domains**: drive → shelf → node/controller → rack → row → data hall → site. Ceph CRUSH rules, ONTAP aggregate mirroring (SyncMirror), and EC across racks implement that.

> *"We have RAID 6, so we're safe"* is a classic IC4 answer. An IC6 asks: "safe from *what*? Shelf loss? Controller loss? Site loss? Human `rm -rf`? Ransomware? Firmware bug in all drives of one batch?"

## 6. Software RAID on Linux (hands-on)

```bash
# Create RAID 6 of 6 disks
mdadm --create /dev/md0 --level=6 --raid-devices=6 /dev/sd[b-g]
cat /proc/mdstat
mdadm --detail /dev/md0

# Simulate failure and rebuild
mdadm /dev/md0 --fail /dev/sdc
mdadm /dev/md0 --remove /dev/sdc
mdadm /dev/md0 --add /dev/sdh

# Tune rebuild speed (KB/s per device)
sysctl dev.raid.speed_limit_min dev.raid.speed_limit_max
echo check > /sys/block/md0/md/sync_action       # scrub
cat /sys/block/md0/md/mismatch_cnt
```

## 7. Choosing a scheme (decision guide)

| Situation | Choice |
|---|---|
| Latency-critical DB on a few SSDs | RAID 10 or array's native all-flash RAID (RAID-DP/6-class) |
| Big NL-SAS capacity pool | RAID 6 / RAID-TEC, small RAID groups, many spares |
| Object store at scale | EC across nodes/racks (k+m with rack-level failure domains) |
| Scratch / reproducible data | RAID 0 acceptable |
| Cloud-native replicas | 3× replication or EC + cross-AZ |

## Interview Q&A chain

1. **"Explain the RAID 5 write penalty."** → "How does a log-structured/WAFL system avoid it?" → "When does RAID 10 still win?"
2. **"Why is RAID 5 discouraged for 16 TB drives?"** → Rebuild time + URE probability + degraded performance window.
3. **"RAID 6 vs erasure coding 8+3 – when would you choose each?"** → Single array with local controllers vs distributed system; network/CPU cost of EC; failure-domain awareness.
4. **"A group is degraded and rebuilding; a second drive shows errors. What do you do?"** → Stop non-essential I/O/jobs, verify backups/snapshot replica is current, do NOT pull drives blindly, check which drive is which (serial/LED), let the vendor-supported process run, consider failing over reads to the DR copy.

### Weak vs strong

| Weak | Strong |
|---|---|
| "RAID 6 tolerates two disks failing." | "…within a RAID group, assuming independent failures. Correlated failures (same batch, same shelf/expander, firmware bug) are why we also use shelf-aware placement, snapshots and replication." |

## Key takeaways

- Parity RAID trades capacity for protection and **pays a write penalty** unless the system writes full stripes.
- **Rebuild time** is the dominant risk with big drives; declustering and extra parity address it.
- RAID/EC protects against **drive** failure only. It is *not* backup.
