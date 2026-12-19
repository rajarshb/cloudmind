# 20 · Deep dive: memory internals

[← Previous](19-interview-scenarios.md) · [Index](README.md) · [Next →](21-concurrency-internals.md)

## Before you start this chapter

This chapter assumes the ideas from chapter 9: each process has a private virtual address space, memory is handled in 4 KiB **pages**, and the CPU translates every virtual address to a physical one. Here we open the box: how that translation is stored and performed, and the performance consequences of it. If "page" and "virtual address" aren't comfortable yet, reread the start of chapter 9 first.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Chapter 9 explained what memory numbers mean. This chapter explains the machinery underneath them: how the CPU turns a virtual address into a physical one, why `mmap` and `read` behave differently, how processes share memory, why huge pages matter, and what the kernel does on multi-socket (NUMA) machines.

## Multi-level page tables

A process uses **virtual addresses**. The CPU's MMU translates each one to a physical address on every memory access, using a tree of tables the kernel maintains per process. A flat table for a 48-bit address space would need 236 entries per process — impossible — so x86_64 uses a **4-level radix tree** where only the branches actually in use exist.

<p align="center"><img src="assets/16-page-table-walk.svg" alt="Four-level page table walk" width="760"></p>

*Figure: Each 9-bit slice of the address indexes one 512-entry table (512 × 8 bytes = exactly one 4 KiB page). The yellow dot is one TLB miss walking CR3 → PGD → PUD → PMD → PTE → the data page. Machines with 5-level paging (LA57) add one more level for 57-bit addresses.*

> **Animation:** A yellow dot performs one TLB miss: from CR3 through the PGD, PUD, PMD and PTE tables to the final 4 KiB page. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

#### Step-by-step: a page-table walk on a TLB miss

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
flowchart LR
    VA["Virtual address<br/>47..39 | 38..30 | 29..21 | 20..12 | 11..0"] --> TLB{"TLB hit?"}
    TLB -->|yes, ~1 cycle| PA["Physical address"]
    TLB -->|no: page walk| CR3["CR3<br/>(per-process root)"]
    CR3 --> PGD["PGD entry<br/>bits 47..39"]
    PGD --> PUD["PUD entry<br/>bits 38..30"]
    PUD -->|"1 GiB huge page"| PA
    PUD --> PMD["PMD entry<br/>bits 29..21"]
    PMD -->|"2 MiB huge page"| PA
    PMD --> PTE["PTE<br/>bits 20..12"]
    PTE --> PA
    PGD -. "not present / no permission" .-> PF["Page fault -> kernel:<br/>demand paging, CoW, swap-in or SIGSEGV"]
    PTE -. "not present" .-> PF
```

1. **TLB lookup** — The CPU looks up the virtual page number in the TLB (tagged with the process PCID). A hit gives the physical frame in about a cycle and the access proceeds. A miss starts the hardware page walk below.
2. **CR3 → PGD** — CR3 holds the physical address of this process's top-level table. Bits 47–39 of the address select one of 512 PGD entries, which points to a PUD table (or is "not present").
3. **PGD → PUD** — Bits 38–30 select a PUD entry. If its "page size" flag is set, it maps a 1 GiB huge page directly and the walk ends here.
4. **PUD → PMD** — Bits 29–21 select a PMD entry. If it maps a 2 MiB huge page (THP or hugetlb), the walk ends here — one level shorter, and one TLB entry covers 512× more memory.
5. **PMD → PTE** — Bits 20–12 select the PTE, which holds the 4 KiB frame number plus flags: present, writable, user, NX, accessed, dirty.
6. **Frame + offset** — The frame address plus bits 11–0 give the physical byte. The translation is cached in the TLB. If any entry was "not present" or the permission check failed, the CPU raises a page fault and the kernel takes over: demand paging, copy-on-write, swap-in, or SIGSEGV.

- **Each process has its own tree**; switching processes loads a new CR3. PCID tags let the TLB keep entries for several processes so a context switch doesn't flush everything.
- **Page table entries carry flags**: present, writable, user/kernel, no-execute (NX), accessed, dirty. Copy-on-write works by marking pages read-only; the write fault tells the kernel to copy. "Accessed" bits drive LRU reclaim decisions.
- **Page tables cost memory.** A process touching 100 GiB with 4 KiB pages needs ~200 MiB of PTEs (`PageTables` in `/proc/meminfo`, `pgtables` in OOM reports). Thousands of processes mapping the same big shared region multiply that.
- **TLB shootdowns.** When a multi-threaded process unmaps or changes permissions on memory, every CPU that might cache that translation must invalidate it, via inter-processor interrupts. Heavy `munmap`/`mprotect` churn in a 64-thread app shows up as high `sy` time and "TLB shootdowns" in `/proc/interrupts`.

## Reading a process's memory map

**sudo cat /proc/$(pgrep -o nginx)/maps (excerpt)**

```text
①                         ②    ③        ④      ⑤          ⑥
55d4c8a00000-55d4c8a28000 r--p 00000000 103:02 1835211    /usr/sbin/nginx
55d4c8a28000-55d4c8b2e000 r-xp 00028000 103:02 1835211    /usr/sbin/nginx
55d4c9e3f000-55d4ca0c4000 rw-p 00000000 00:00 0          [heap]
7f3a1c000000-7f3a1c021000 rw-p 00000000 00:00 0
7f3a2d400000-7f3a2d600000 rw-s 00000000 00:01 4120       /dev/shm/cache
7f3a2e1c2000-7f3a2e357000 r-xp 00028000 103:02 1842210    /usr/lib/x86_64-linux-gnu/libc.so.6
7ffd5e1f0000-7ffd5e211000 rw-p 00000000 00:00 0          [stack]
```

**What each numbered field means:**

- **①** **Virtual address range** of this mapping (a VMA, "virtual memory area"). Low addresses = program and heap; `7f…` = shared libraries and `mmap` regions; `7ffd…` = stack.
- **②** **Permissions** r/w/x plus `p` private (copy-on-write) or `s` shared (writes visible to every process mapping it). Code is `r-xp`, data `rw-p`. A `rwx` mapping is a security smell (JITs excepted).
- **③** **Offset** into the backing file where this mapping starts.
- **④** **Device** major:minor of the file's filesystem; `00:00` = anonymous memory.
- **⑤** **Inode** of the backing file; 0 for anonymous.
- **⑥** **Name**: a file, `[heap]`, `[stack]`, `[vdso]`, or blank for anonymous `mmap` (large `malloc`s and thread stacks live here). `(deleted)` means the file was removed but is still mapped.

**Per-process memory accounting**

```bash
$ sudo cat /proc/PID/smaps_rollup     # Rss, Pss, Shared_*, Private_*, Anonymous, AnonHugePages, Swap
$ sudo pmap -x PID | sort -k3 -n | tail  # biggest mappings by RSS
$ grep -E 'PageTables|AnonHugePages|Shmem' /proc/meminfo
```

## `mmap` vs `read`

<p align="center"><img src="assets/17-mmap-vs-read.svg" alt="read versus mmap data path" width="760"></p>

*Figure: read() copies bytes from the page cache into your buffer on every call (the red flowing line). mmap() points your page table at the page cache page itself; after the first page fault, access is a plain memory load with no syscall and no copy.*

> **Animation:** The red dashed line flows on the read() side to show the copy made on every call; the mmap side has no copy at all. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

|   | `read()` / `pread()` | `mmap()` |
|---|---|---|
| Cost per access | Syscall + memcpy every call | Page fault on first touch of each page, then plain loads |
| Memory | Data exists twice (page cache + your buffer) | Shared with page cache; counted as file-backed RSS |
| Errors | Clean return value (EIO) | **SIGBUS** if the file is truncated or the disk errors under you |
| Control | You decide what's in memory | Kernel decides (readahead, eviction); hints via `madvise` |
| Hidden costs | — | Page table memory, TLB pressure, TLB shootdowns on `munmap`, `mmap_lock` contention in many-threaded processes |
| Who uses it | PostgreSQL (own buffer pool + read/write), most servers | LMDB, Prometheus TSDB, ELF loader for every binary, Kafka index files |

Rule of thumb for interviews: `mmap` wins for read-mostly random access to data that fits in memory and is shared by many processes; explicit I/O wins when you need predictable latency, error handling and control over caching — which is why many databases avoid it for their main data files.

## Shared memory

| Mechanism | How | See it with |
|---|---|---|
| POSIX shm | `shm_open()` creates a file in `/dev/shm` (a tmpfs), then `mmap(MAP_SHARED)` | `ls -l /dev/shm`, `df -h /dev/shm` |
| System V shm | `shmget()` / `shmat()`; older DBs (Oracle, older PostgreSQL) | `ipcs -m`, limits `kernel.shmmax`/`shmall` |
| Anonymous shared | `mmap(MAP_SHARED\|MAP_ANONYMOUS)` before `fork()` — parent and children share it | `rw-s` lines in maps |
| memfd | `memfd_create()`: anonymous file passed over a Unix socket | `/memfd:` names in maps |

All of these show up as `Shmem` in `/proc/meminfo` ("shared" in `free`). Shmem is **not** freed by dropping caches; it can only be swapped. A full `/dev/shm` eats RAM, and in a cgroup it is charged to the container that wrote it.

> [!WARNING]
> **Classic container failure:** Docker gives containers a 64 MiB `/dev/shm` by default. PyTorch DataLoader workers pass batches through shared memory, so training crashes with "bus error" or "unable to write to file /torch_…". Fix: `docker run --shm-size=16g`, or in Kubernetes mount an `emptyDir` with `medium: Memory` at `/dev/shm`.

## Huge pages

A TLB has a few thousand entries. With 4 KiB pages that covers only a few MiB; with 2 MiB pages, several GiB. Huge pages are mapped one level higher in the tree (a 2 MiB page is a PMD entry, a 1 GiB page a PUD entry), so a TLB miss is also a shorter walk.

|   | Transparent Huge Pages (THP) | HugeTLB (explicit, preallocated) |
|---|---|---|
| How | Kernel promotes anonymous memory to 2 MiB pages automatically or when the app calls `madvise(MADV_HUGEPAGE)` | Admin reserves a pool: `vm.nr_hugepages` or boot args `hugepagesz=1G hugepages=64`; apps use `MAP_HUGETLB` or hugetlbfs |
| Settings | `/sys/kernel/mm/transparent_hugepage/enabled`: always / madvise / never; `defrag` controls stall-to-compact behaviour | Pool is never swapped or reclaimed; unused pages are wasted RAM |
| Risk | Compaction stalls, khugepaged CPU, memory bloat (a 2 MiB page for 4 KiB of use) | Must size it right; 1 GiB pages usually need reserving at boot because RAM fragments |
| Typical users | JVMs (`-XX:+UseTransparentHugePages`), general workloads with madvise | Oracle, DPDK, VMs (QEMU), some HPC/AI jobs, RDMA buffers |

**grep -i huge /proc/meminfo**

```text
AnonHugePages:   4096000 kB ①
ShmemHugePages:        0 kB
FileHugePages:         0 kB
HugePages_Total:     512    ②
HugePages_Free:      128    ③
HugePages_Rsvd:       64    ④
HugePages_Surp:        0    ⑤
Hugepagesize:       2048 kB
Hugetlb:         1048576 kB ⑥
```

**What each numbered field means:**

- **①** **AnonHugePages**: memory currently backed by THP (≈ 3.9 GiB here). Per process: `AnonHugePages` in smaps_rollup.
- **②** **HugePages_Total**: size of the explicit 2 MiB pool (512 × 2 MiB = 1 GiB).
- **③** **Free**: pages not yet faulted in by anyone.
- **④** **Rsvd**: promised to a mapping but not yet touched. Truly available for a new user = Free − Rsvd = 64. Running out gives `mmap` ENOMEM or SIGBUS at fault time.
- **⑤** **Surp**: surplus pages allocated beyond the pool (allowed by `vm.nr_overcommit_hugepages`).
- **⑥** **Hugetlb**: total RAM held by all hugetlb pools. This RAM is gone from the normal page allocator even if unused — a classic "where did my memory go?" answer.

## NUMA: memory has a location

**numactl --hardware**

```text
available: 2 nodes (0-1)
node 0 cpus: 0-31 64-95        ①
node 0 size: 257598 MB
node 0 free: 18200 MB          ②
node 1 cpus: 32-63 96-127
node 1 size: 258041 MB
node 1 free: 201430 MB
node distances:                ③
node   0   1
  0:  10  21
  1:  21  10
```

**What each numbered field means:**

- **①** **Which CPUs belong to each node**. 0-31 are physical cores, 64-95 their hyperthread siblings.
- **②** **Imbalance**: node 0 has 18 GB free, node 1 has 201 GB. Processes on node 0 will either allocate remotely (slower) or trigger reclaim on node 0 while node 1 sits idle, depending on `vm.zone_reclaim_mode` (keep it 0 for most workloads).
- **③** **Relative access cost**: 10 = local, 21 ≈ 2.1× the latency to reach the other socket's memory.

**NUMA tools**

```bash
$ numastat                      # numa_hit / numa_miss / numa_foreign / other_node per node: misses = remote allocations
$ numastat -p postgres          # where one process's memory lives, per node
$ numactl --cpunodebind=0 --membind=0 ./server     # pin CPU and memory to node 0
$ numactl --interleave=all ./bigcache              # spread evenly (good for one huge shared cache)
$ sysctl kernel.numa_balancing  # 1 = automatic NUMA balancing on
$ grep -E 'numa_hint_faults|numa_pages_migrated' /proc/vmstat
```

**Automatic NUMA balancing** works by periodically unmapping a process's pages so the next access causes a "NUMA hinting fault". The kernel learns which node touches each page, then migrates pages toward the CPU that uses them, or moves the task toward its memory. It helps long-running unpinned workloads, but costs page faults and migrations. Latency-critical services that are already pinned with `numactl`, cpusets or Kubernetes' Topology Manager often disable it. Rising `numa_pages_migrated` along with latency spikes is the tell-tale sign.

> [!IMPORTANT]
> **Interview check — chapter 20**
>
> **Q: Why are page tables multi-level instead of one flat array?** A flat table for 48-bit addresses with 4 KiB pages needs 236 entries (512 GiB) per process. A radix tree only allocates the branches that cover addresses actually in use, so a small process needs a few pages of tables. The cost is up to four dependent memory reads per TLB miss, which the TLB, page-walk caches and huge pages exist to hide.
>
> **Q: A 64-thread service spends 30% in sys time; perf shows `flush_tlb_mm_range` and `native_flush_tlb_multi`. What's going on?** TLB shootdowns: the process frequently unmaps or changes protections on memory (allocator returning memory with `munmap`/`madvise(DONTNEED)`, mapping files repeatedly), and every change forces IPIs to all CPUs running its threads. Fixes: tune the allocator to keep memory (jemalloc/tcmalloc decay settings), reuse mappings, reduce threads spread across sockets, use huge pages.
>
> **Q: When would you choose hugetlbfs over THP?** When you need guaranteed, never-swapped, never-compacted large pages with predictable latency, and you can size the pool in advance — databases like Oracle, DPDK packet buffers, VM guest memory, RDMA-registered buffers. THP is opportunistic: no reservation, but possible compaction stalls and bloat.

---

[← Previous](19-interview-scenarios.md) · [Index](README.md) · [Next →](21-concurrency-internals.md)
