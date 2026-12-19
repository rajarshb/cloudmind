# 9 · Memory: what "used" really means

[← Previous](08-boot-systemd-logs.md) · [Index](README.md) · [Next →](10-cpu-scheduling-load.md)

## Start from zero: what memory is and why it is managed this way

**RAM** is a huge array of bytes, each with a numeric **address**. The CPU reads and writes RAM by address. It is fast compared with storage but small and volatile (lost at power-off). The speed gaps between the layers explain almost every memory design decision in Linux:

| Where data is | Typical access time | If 1 ns were 1 second… |
|---|---|---|
| CPU L1 cache | ~1 ns | 1 second |
| RAM | ~100 ns | under 2 minutes |
| NVMe SSD read | ~20–100 µs | 6 hours to a day |
| Spinning disk seek | ~5–10 ms | 2 to 4 months |
| Network round trip across a region | ~1 ms in-AZ … 70 ms cross-country | 12 days … 2 years |

Two consequences follow. First, **keeping disk data in RAM is enormously valuable**, so Linux uses every spare byte of RAM as a cache of file contents (the **page cache**) — which is why "free" memory looks low on a healthy server. Second, **running out of RAM and falling back to disk (swap) is enormously expensive**, which is why memory pressure turns a fast server into a crawling one.

### Why programs don't use physical addresses directly

If every program used real RAM addresses, three things would go wrong: programs could read or overwrite each other's memory (no security); each program would need to know in advance which free addresses it may use (impossible when programs come and go); and a program needing 1 GB in one piece might not find a contiguous 1 GB gap even if enough total memory is free.

**Virtual memory** solves all three. Each process gets its own private, imaginary address space starting near zero. The kernel cuts memory into fixed-size **pages** (4 KiB) and keeps, for each process, a table that maps each virtual page to some physical page (a "frame") anywhere in RAM — or to nothing yet. The CPU's memory management unit (MMU) translates every address through that table in hardware. So two processes can both use address 0x400000 and get completely different physical memory, a program's memory can be scattered all over RAM while looking contiguous to the program, and pages can be given out only when actually touched. Chapter 20 shows the translation machinery in detail.

**Swap** is disk space where the kernel can park memory pages that haven't been used for a while, freeing RAM for something more useful. A little swap use is fine; constant moving of pages in and out ("thrashing") makes everything slow because every access to a swapped-out page becomes a disk read.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## Virtual memory

Every process thinks it has a huge private address space (128 TiB on x86_64). The kernel maps **pages** (4 KiB, or 2 MiB/1 GiB huge pages) of that virtual space onto physical RAM using **page tables**; the CPU's MMU translates addresses on every access, caching translations in the **TLB**. A page is only given physical RAM when first touched (**demand paging**). Touching an unmapped page causes a **page fault**: *minor* if the kernel can satisfy it from RAM (zero page, page cache, CoW), *major* if it must read from disk (slow — watch `majflt`).

<p align="center"><img src="assets/07-virtual-memory-mapping.svg" alt="Virtual to physical memory mapping" width="760"></p>

*Figure: Both processes map the same physical libc pages (that's why RSS double-counts). The "reserved, untouched" region counts toward VSZ but uses no RAM. Spare RAM holds the page cache.*

> **Animation:** Dashed blue lines flow through the page table to the shared libc page, showing two processes mapping the same physical memory. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

## Reading `free -h`

**free -h**

```text
               total        used        free      shared  buff/cache   available
Mem:            15Gi       ①9.8Gi       ②410Mi      ③1.2Gi       ④5.4Gi       ⑤4.9Gi
Swap:          2.0Gi       ⑥380Mi       1.6Gi
```

**What each numbered field means:**

- **①** **used** = total − free − buff/cache (roughly: memory owned by processes and the kernel that can't be easily dropped).
- **②** **free** = completely unused. Low is *good*: idle RAM is wasted RAM. Never alert on this.
- **③** **shared** = mostly tmpfs (`/dev/shm`, `/run`) and shared memory. tmpfs files can't be dropped like cache.
- **④** **buff/cache** = page cache (file contents) + buffers (block metadata) + reclaimable slab. The kernel drops clean cache instantly when apps need memory.
- **⑤** **available** = the number to watch. Kernel's estimate (`MemAvailable`) of how much a new workload can get without swapping. When this nears 0, you're in trouble.
- **⑥** **Swap used**: cold pages pushed out at some point. Fine if stable. Problem only if pages are actively moving (vmstat `si`/`so` &gt; 0 continuously) — that's thrashing.

> [!TIP]
> **"Linux ate my RAM"** is the canonical beginner mistake. Cache is free memory doing useful work. `echo 3 > /proc/sys/vm/drop_caches` "frees" it but makes everything slower until the cache warms again — don't do it in production except for benchmarks.

## Key lines of `/proc/meminfo`

| Field | Meaning |
|---|---|
| MemAvailable | What `free` shows as available |
| Cached / Buffers | Page cache / block device buffers |
| Active / Inactive (anon, file) | LRU lists. Reclaim takes from inactive first. Anon = process heap/stack (can only go to swap); file = cache (can be dropped or written back) |
| Dirty / Writeback | Modified file pages not yet on disk / being written now. Huge Dirty → write stalls coming |
| Slab, SReclaimable, SUnreclaim | Kernel object caches (dentries, inodes). Big SUnreclaim growth = kernel memory leak |
| AnonHugePages, HugePages_* | Transparent huge pages / preallocated huge pages |
| Committed_AS vs CommitLimit | Memory promised to processes vs the limit under strict overcommit |

## Overcommit and the OOM killer

Linux lets processes `malloc` more than exists (**overcommit**), betting they won't touch it all. Setting `vm.overcommit_memory`: 0 = heuristic (default), 1 = always allow, 2 = strict (limit = swap + RAM × `overcommit_ratio`). When memory truly runs out and reclaim can't free enough, the **OOM killer** picks a victim by `oom_score` (mostly by memory size, adjusted by `oom_score_adj` from −1000 = never kill to +1000) and sends SIGKILL. In containers, hitting the cgroup's `memory.max` triggers a cgroup-local OOM kill (Kubernetes shows `OOMKilled`, exit code 137).

**dmesg -T \| grep -A3 -i "killed process"**

```text
[Sat Dec 19 09:58:41 2026] Out of memory: ①Killed process 2231 (java) total-vm:8123456kB, ②anon-rss:3912040kB, file-rss:1024kB, shmem-rss:0kB, UID:1001 pgtables:9120kB ③oom_score_adj:0
[Sat Dec 19 09:58:41 2026] ④Memory cgroup out of memory: Killed process 8812 (python) … constraint=CONSTRAINT_MEMCG
```

**What each numbered field means:**

- **①** Who died and their PID.
- **②** **anon-rss**: the heap that couldn't be reclaimed. That's the real footprint.
- **③** Adjustment applied (critical daemons like sshd get −1000).
- **④** `CONSTRAINT_MEMCG` = the cgroup/container limit was hit, not the whole host. Raise the limit or fix the leak; host RAM may be fine.

## vmstat: memory and everything else, live

**vmstat 1 5 (first line = averages since boot: ignore it)**

```text
procs -----------memory---------- ---swap-- -----io---- -system-- -------cpu-------
 r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st
①9 ②4 389120 ③41200  20400 5400000 ④820 1310 ⑤9800  4200 ⑥9100 22000 55 12  8 25  0
```

**What each numbered field means:**

- **①** **r**: runnable tasks (running + waiting for CPU). If consistently &gt; number of CPUs → CPU saturation.
- **②** **b**: tasks blocked in uninterruptible sleep (D), usually on I/O.
- **③** **free / buff / cache** in KiB.
- **④** **si / so**: KiB/s swapped in / out. Non-zero every second = memory pressure, everything slows. This is the line that matters, not "swap used".
- **⑤** **bi / bo**: blocks read/written per second (block device I/O).
- **⑥** **in / cs**: interrupts and context switches per second. Sudden cs spikes = lock contention or too many threads.

Reading this sample as a whole: high runnable (9), several blocked (4), active swapping (si/so), 25% iowait → this host is **out of memory and thrashing**; the disk I/O is largely swap traffic. Fix memory, and CPU and disk will calm down.

## PSI: pressure stall information

Modern kernels (4.20+) report how much time tasks were *stalled* waiting on a resource — a direct measure of "is this hurting?".

**cat /proc/pressure/memory**

```text
some avg10=12.40 avg60=8.10 avg300=3.02 total=1823312
full avg10=4.10 avg60=2.20 avg300=0.80 total=512311
# some: % of time at least one task was stalled on memory. full: % of time ALL non-idle tasks were stalled.
# also /proc/pressure/cpu and /proc/pressure/io; per cgroup in memory.pressure etc. systemd-oomd and Meta's oomd act on these.
```

### Deep dive: what happens when memory runs low

```mermaid
flowchart TD
    A["Allocation request (page fault / malloc touch / page cache)"] --> B{"free > low watermark?"}
    B -->|yes| OK["page allocated immediately"]
    B -->|no| K["wake kswapd (background reclaim)"]
    K --> C{"free > min watermark?"}
    C -->|yes| OK
    C -->|no| D["DIRECT RECLAIM in the allocating task<br/>(app stalls -> latency, PSI 'some/full')"]
    D --> E["scan inactive LRU lists"]
    E --> F["drop clean page cache"]
    E --> G["write back dirty pages"]
    E --> H["swap out anonymous pages (if swap)"]
    E --> I["shrink slab (dentries, inodes)"]
    F --> J{"enough freed?"}
    G --> J
    H --> J
    I --> J
    J -->|yes| OK
    J -->|no, retries exhausted| O["OOM killer: pick max oom_score,<br/>SIGKILL, log to dmesg"]
```

Inside a cgroup the same loop runs against the cgroup's own limit (`memory.high` triggers throttled reclaim, `memory.max` triggers cgroup-local reclaim and then a cgroup OOM kill), even if the host has plenty of free memory.

> [!IMPORTANT]
> **Interview check — chapter 9**
>
> **Q: Difference between VSZ and RSS? Which one do you alert on?** VSZ = mapped virtual space, including untouched reservations; RSS = pages in RAM now, including shared ones. Neither alone; for the host, alert on MemAvailable and PSI; for a container, on working set vs its limit.
>
> **Q: How do you find a memory leak on a running box?** Track RSS/PSS of the suspect over time (`pidstat -r 60`, `ps -o rss` in a loop, metrics). Check whether it's anon (heap) vs file. Inspect `/proc/PID/smaps_rollup` and `pmap -x PID` for growing regions. Then language tooling: heap dumps (JVM), tracemalloc (Python), pprof (Go), `valgrind`/`heaptrack` (C/C++). If it's kernel memory (Slab/SUnreclaim growing), use `slabtop`.

---

[← Previous](08-boot-systemd-logs.md) · [Index](README.md) · [Next →](10-cpu-scheduling-load.md)
