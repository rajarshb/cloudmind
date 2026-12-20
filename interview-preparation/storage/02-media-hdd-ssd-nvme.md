# 02 · Storage Media: HDD, SSD, NVMe, Tape

> **Level:** Beginner → Intermediate
> **Goal:** Understand how each medium physically works, so performance and failure behaviour stop being magic.

---

## 0. Start from zero: how do HDDs, SSDs and NVMe actually store bits?

### 0.1 The hard disk: a record player that stores magnetism

Inside an HDD are one or more **platters** (shiny, rigid discs) coated with a magnetic material. They spin constantly (7,200 times per minute for a "7.2K" drive). A tiny **head** on a moving **arm** hovers a few nanometres above the surface. To write, it magnetises a microscopic spot north or south (a 0 or a 1). To read, it senses which way the spot points.

```
        arm ──►  ╲___head
   ┌─────────────────────────┐
   │   ╭────── track ─────╮  │   Platter spins under the head.
   │   │  ┌──sector──┐    │  │   The arm moves in/out to choose a TRACK.
   │   │  │ 512 B /  │    │  │   Data on the track passes under the head as it spins.
   │   │  │ 4 KB     │    │  │
   │   ╰──────────────────╯  │
   └─────────────────────────┘
```

- **Track:** one circle on the platter. **Sector:** a small slice of a track holding 512 bytes (older) or 4,096 bytes (modern, "4Kn" / "Advanced Format"). The sector is the smallest piece the disk can read or write.
- The drive hides all the geometry from the computer and presents just the numbered list of sectors (the **LBA**, chapter 01). The drive's own controller works out which platter, track and sector LBA 5,000,000 lives on.

### 0.2 Why a spinning disk is slow, in numbers you can calculate

To read a random sector the drive must do three things in order:

1. **Seek:** move the arm to the right track. About **4 ms** on average (arm is a physical object with mass).
2. **Rotational latency:** wait for the sector to spin under the head. On average **half a rotation**. At 7,200 RPM one rotation takes 60 s ÷ 7,200 = 8.33 ms, so half is **4.17 ms**.
3. **Transfer:** actually read the data (microseconds for 4 KB).

**Total ≈ 4 + 4.17 + ~0.05 ≈ 8.2 ms per random read.**
Therefore a drive can finish about **1 ÷ 0.0082 ≈ 120 random operations per second (IOPS)**. A 15K RPM drive halves rotational latency (2 ms) and has a faster seek, giving roughly 175-210 IOPS.

By contrast, if you read a long continuous run of sectors (**sequential**), the arm does not move: data streams off the spinning platter at ~200 MB/s. So the *same drive* can do 120 IOPS of random 4 KB (= 0.5 MB/s!) or 200 MB/s sequential. **That 400× difference is the single most important fact about spinning disks.** Almost every storage trick (caches, write buffering, log-structured layouts) exists to turn random access into sequential access.

### 0.3 The SSD: no moving parts, but a strange rule

An SSD stores bits as electrical charge trapped inside tiny transistor cells made of **NAND flash**. No arm, no spinning, so there is no seek time: random reads take ~0.1 ms (100 µs), about **80× faster than an HDD**, and parallel chips deliver tens to hundreds of thousands of IOPS.

But flash has a physical rule that surprises everyone:

> **You can write to an empty flash page, but you cannot overwrite it. To change data, you must first erase it, and erasing works only on a large group of pages (a *block*, millions of bytes) at once.**

- Smallest thing you can **write**: a *page* (4-16 KB).
- Smallest thing you can **erase**: a *block* (e.g. 256 pages ≈ 4 MB).

> **Analogy: a notebook where you can only write on blank lines, and the only eraser is one that wipes a whole page at once.** To change one word, you can't rub it out. Instead you write the corrected line somewhere blank, and mark the old line "ignore". Eventually, when a page is mostly "ignore" marks, you copy the few good lines onto a fresh page and wipe the old one.

That is exactly what the SSD's internal software, the **FTL (Flash Translation Layer)**, does:

```
Host: "write LBA 100 = new data"
FTL : 1. writes new data to an EMPTY page, e.g. block 7 page 3
      2. updates its map:  LBA 100 → (block 7, page 3)
      3. marks the OLD page (block 2, page 9) as INVALID (stale)
Later (background): "garbage collection"
      block 2 is 90% invalid → copy its 10% valid pages to a fresh block → ERASE block 2 → reusable
```

### 0.4 Write amplification: why SSDs wear out and slow down

![SSD garbage collection](assets/15-ssd-garbage-collection.svg)

Garbage collection means the SSD sometimes writes **more** data internally than the host asked for. The ratio is the **write amplification factor (WAF)**.

**Worked example:** a block holds 100 pages. GC picks a block where 80 pages are still valid and 20 are stale. To free 20 pages of space, it must copy 80 pages first. So to make room for 20 new host pages it performs 80 + 20 = 100 page writes. **WAF = 100 ÷ 20 = 5.** A fuller drive means the best candidate block has more valid pages, so WAF rises and performance falls. This is why:

- SSDs get **slower as they fill up**, and why vendors keep hidden spare space (**over-provisioning**).
- **TRIM / UNMAP** exists: the OS tells the SSD "these blocks are deleted", so GC doesn't waste effort copying dead data.
- Each cell survives only a limited number of erase cycles (about 3,000 for TLC, 1,000 for QLC), so endurance is rated in **DWPD** (full-drive-writes per day over the warranty).

### 0.5 TLC, QLC: why "more bits per cell" is cheaper but worse

A cell holds charge levels. 1 bit/cell (SLC) needs 2 levels; 3 bits/cell (TLC) needs 8 levels; 4 bits/cell (QLC) needs 16 levels. Packing more levels into the same cell gives **more capacity per dollar** but makes the levels harder to tell apart, so reads/writes are slower and the cell wears out sooner. This is why QLC is good for read-heavy data and TLC for mixed workloads.

### 0.6 NVMe: not faster flash, a better road

SATA/SAS were designed for spinning disks, which can only do one thing at a time: they offer **one queue** of about 32-256 commands. An SSD has dozens of flash chips that could all work in parallel, but a single narrow queue keeps most of them idle.

> **Analogy:** SATA is a bank with **one** teller window. NVMe is a bank with **64,000 windows**, each with a long line, and a separate set of windows for each CPU core, so cores never queue behind one another.

NVMe talks directly over **PCIe** (the CPU's own high-speed bus) with this many-queue design (up to 64K queues × 64K commands). Same flash chips, but much less waiting and CPU overhead. That is why NVMe latency is ~70-100 µs versus ~150-250 µs for a SATA SSD, and why one NVMe drive can do 1,000,000+ IOPS.

### 0.7 Putting the media in order

![Media hierarchy](assets/14-media-hierarchy.svg)

```
Speed to reach (random read):   RAM 0.0001 ms  <  NVMe 0.08 ms  <  SATA SSD 0.2 ms  <  HDD 8 ms  <  Tape: minutes
Cost per TB:                    RAM $$$$$      >  NVMe $$$     >  SATA SSD $$    >  HDD $        >  Tape: ¢
```

Real storage systems **mix** them: a little fast, expensive media in front (cache) and lots of cheap media behind (capacity), moving hot data forward. You will see this idea again and again.

---

## 1. Hard disk drives (HDD) (reference section)


**Physical model:** spinning platters, a head on an arm, data in tracks/sectors.

Time for a random I/O = **seek** (move arm) + **rotational latency** (wait for sector) + **transfer**.

| Drive | RPM | Avg rotational latency | Random IOPS (approx.) |
|---|---|---|---|
| 15K SAS | 15,000 | 2 ms | 175–210 |
| 10K SAS | 10,000 | 3 ms | 125–150 |
| 7.2K NL-SAS / SATA | 7,200 | 4.2 ms | 75–100 |

Sequential throughput is 150–280 MB/s per drive regardless of RPM-class. That is why HDDs are *great* for sequential/backup and *terrible* for random.

**Interfaces**

- **SATA** – cheap, single queue (32 commands via NCQ), half-duplex-ish. Desktop/nearline.
- **SAS** – enterprise, dual-ported (two controllers can reach one drive = no single path failure), 256+ queue depth, 12/24 Gb/s lanes.
- **NL-SAS** – SATA-class platters with a SAS interface (cheap capacity with dual-port).

**HDD failure modes:** head crash, bad sectors (reallocated/pending), vibration, firmware bugs, slow-drive ("gray failure"), bit rot (UBER ~1 per 10¹⁵ bits for enterprise).

**SMR vs CMR:** Shingled recording overlaps tracks → higher density, but **random writes are painfully slow** (read-modify-write of zones). Never put SMR in a general RAID/array pool.

## 2. Solid-state drives (SSD)

**Building blocks:** NAND flash chips, a controller, DRAM cache, firmware (FTL – Flash Translation Layer).

### 2.1 NAND facts that explain everything

- Data is written in **pages** (4–16 KiB) but erased in **blocks** (hundreds of pages, e.g. 4–16 MiB).
- You **cannot overwrite** a page; you must erase the whole block first.
- So the FTL writes new data to a fresh page and marks the old one **invalid**. Later, **garbage collection (GC)** copies still-valid pages out of a block and erases it.
- Result: **write amplification (WA)** = bytes physically written ÷ bytes the host wrote. WA > 1 wears the drive out and steals performance.
- Cells wear out: limited **program/erase (P/E) cycles**.

| Cell type | Bits/cell | Endurance (P/E) | Typical use |
|---|---|---|---|
| SLC | 1 | ~100 K | Caches/legacy |
| MLC | 2 | ~10 K | Enterprise (older) |
| **TLC** | 3 | ~3 K | Mainstream enterprise |
| **QLC** | 4 | ~1 K | Read-intensive, capacity flash |
| PLC | 5 | emerging | — |

- **DWPD** (Drive Writes Per Day): endurance rating over the warranty. 1 DWPD read-intensive, 3 DWPD mixed-use, 10+ write-intensive.
- **Over-provisioning (OP):** spare NAND hidden from the host to give GC room. More OP → lower WA, steadier latency.
- **TRIM / UNMAP:** the host tells the SSD which blocks are free so GC doesn't copy dead data. Without it, performance degrades over time.

### 2.2 Why SSD performance "falls off a cliff"

When the drive is full *and* writes are sustained, GC runs constantly (**steady-state** performance). Spec-sheet numbers are *fresh-out-of-box*. Always benchmark **preconditioned** drives (fill 2×, then test).

### 2.3 Gray failure & tail latency

SSDs rarely die cleanly; they get **slow** (GC storms, firmware hiccups, a failing die). One slow drive can drag a whole RAID group's p99. Good arrays detect and "fail-in-place" or proactively evict slow drives.

## 3. NVMe

NVMe is a protocol designed for flash over **PCIe**, replacing SCSI's single-queue design.

| | SATA/SAS (AHCI/SCSI) | NVMe |
|---|---|---|
| Queues | 1 queue, 32 (SATA) / ~256 (SAS) deep | **64K queues × 64K commands** |
| Per-CPU queues | No (lock contention) | Yes (one submission/completion queue pair per core) |
| Latency overhead | Higher | ~Lower by 10+ µs |
| Bus | SATA 6 Gb/s, SAS 12/24 Gb/s | PCIe lanes (x4 Gen4 ≈ 7.9 GB/s, Gen5 ≈ 15.8 GB/s) |

**Form factors:** U.2/U.3 (2.5″ hot-swap), **E1.S / E3.S** (EDSFF, dense, hot-swap), M.2 (boot, not enterprise bulk), add-in cards.

**NVMe namespaces:** an NVMe "LUN" equivalent. **ZNS (Zoned Namespaces)** and **FDP (Flexible Data Placement)** let the host steer data to reduce write amplification.

## 4. Other media

| Media | Notes |
|---|---|
| **Storage-class memory (Optane, discontinued)** | Byte-addressable, ~10 µs; was used as cache/tier. Concepts live on in CXL memory. |
| **Tape (LTO-9 18 TB native)** | $/TB lowest, air-gapped, great for long-term archive & ransomware recovery; sequential access, minutes to first byte |
| **Optical / glass** | Niche archival |
| **DRAM / NVRAM** | Array write buffers, battery/supercap-backed |

## 5. Comparison cheat table

| | HDD (NL-SAS) | SATA SSD | NVMe SSD |
|---|---|---|---|
| Random read latency | 8–12 ms | 0.1–0.25 ms | 0.07–0.15 ms |
| Random 4K IOPS/drive | ~100 | 50–100 K | 500 K–1.5 M |
| Throughput/drive | ~250 MB/s | ~550 MB/s | 3–14 GB/s |
| $/TB (relative) | 1× | ~5–8× | ~6–10× |
| Failure style | Mechanical, often warns | Wear/firmware | Wear/firmware; can brick suddenly |
| Best use | Capacity, backup, cold | Read-heavy tier | Latency & IOPS-critical, AI |

## 6. Health, monitoring and commands (Linux host view)

```bash
# What do I have?
lsblk -d -o NAME,SIZE,ROTA,TYPE,MODEL,TRAN      # ROTA=1 → rotational
cat /sys/block/sda/queue/rotational

# SMART (SATA/SAS)
smartctl -a /dev/sda                            # reallocated, pending, CRC errors
smartctl -H /dev/sda

# NVMe health
nvme list
nvme smart-log /dev/nvme0n1                      # percentage_used, media_errors, temperature
nvme id-ctrl /dev/nvme0 | head -30
nvme error-log /dev/nvme0n1

# Benchmark (never on prod data!)
fio --name=randread --filename=/dev/nvme0n1 --rw=randread --bs=4k \
    --iodepth=32 --numjobs=4 --direct=1 --runtime=60 --group_reporting
```

**Attributes that matter:** `Reallocated_Sector_Ct`, `Current_Pending_Sector`, `UDMA_CRC_Error_Count` (cable!), `Percentage Used` (NVMe), `Media and Data Integrity Errors`, `Available Spare`.

## 7. Under the hood: why SSD writes feel "fast then slow"

1. The host writes → SSD controller buffers it in DRAM/SLC cache → ack (fast).
2. The pSLC cache drains to TLC/QLC in the background.
3. When the cache fills (sustained write), the drive writes direct to QLC (e.g. 100 MB/s) → steep slowdown.
4. If the drive is also >80% full, GC competes → latency spikes.

## Interview Q&A chain

1. **"Why does an SSD need TRIM / why does write amplification matter?"**
   → "How does over-provisioning help?" → "How would you measure WA in production?" (SMART vendor attributes: host writes vs NAND writes.)
2. **"What's the difference between SAS and NVMe?"**
   → "Why does NVMe have lower latency at the same media speed?" (Queue model, no SCSI translation layer, per-core queues, fewer interrupts/context switches.)
3. **"A RAID group's latency doubled but no drive is failed. Ideas?"**
   → Slow drive (gray failure), GC storm on near-full SSDs, scrub/rebuild running, a failing SAS cable/expander (CRC errors), firmware bug.

### Weak vs strong

| Weak | Strong |
|---|---|
| "SSDs are just faster disks." | "SSDs have asymmetric behaviour: reads are cheap, writes need erase blocks, GC and wear. Steady-state with a full drive is very different from spec-sheet numbers." |
| "NVMe is faster than SSD." | "NVMe is a protocol/interface over PCIe; SATA/SAS SSDs and NVMe SSDs can use the same NAND. The win is parallelism and low overhead." |

## Key takeaways

- HDD = mechanical latency (ms); SSD = flash with erase-block constraints; NVMe = flash with a modern parallel protocol.
- **Endurance (DWPD), over-provisioning, TRIM and steady-state** decide real SSD behaviour.
- The *slow* drive, not the *dead* drive, causes most production incidents.
