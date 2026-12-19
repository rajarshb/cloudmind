# 10 · CPU, scheduling and load average

[← Previous](09-memory.md) · [Index](README.md) · [Next →](11-storage-and-io.md)

## What load average really is

Load average is an exponentially damped moving average of the number of tasks that are **runnable (R) plus in uninterruptible sleep (D)**, over 1, 5 and 15 minutes. It is *not* a CPU percentage. Linux is unusual in counting D-state — so load can be high on an idle CPU if many tasks wait on disk or a hung NFS mount.

<p align="center"><img src="assets/06-run-queue-and-load-average.svg" alt="Run queue and CPUs" width="760"></p>

> **Animation:** The three waiting tasks in the run queue pulse while all four CPUs are busy: load average counts both the running and the waiting tasks. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

**How to judge it:** divide by CPU count. Load 8 on 32 cores is idle; load 8 on 2 cores means tasks wait. Then find out *what kind* of load: high `r` in vmstat with low `id` = CPU-bound; high `b` and D-state processes with high `wa` = I/O-bound. The three numbers give a trend: 1-min &gt; 15-min means getting worse.

## Per-CPU and per-process views

**mpstat -P ALL 1 (from sysstat)**

```text
CPU    %usr  %nice  %sys %iowait  %irq  %soft %steal  %idle
all   26.10   0.00  3.20    0.10  0.00   0.90   0.00  69.70
  0  ①99.00   0.00  1.00    0.00  0.00   0.00   0.00   0.00
  1    2.00   0.00  1.00    0.00  0.00  ②18.00   0.00  79.00
  2    1.00   0.00  0.00    0.00  0.00   0.00   0.00  99.00
  3    2.00   0.00  1.00    0.00  0.00   0.00   0.00  97.00
```

**What each numbered field means:**

- **①** One CPU pinned at 100% while the average says 26%: a **single-threaded bottleneck** (one hot thread, a lock, a single-threaded event loop like Redis or a Node process). Averages hide this; always look per CPU.
- **②** High **%soft** on one CPU: network packet processing all landing on one core. Fix with RSS/RPS/irqbalance to spread NIC queues across cores.

**pidstat 1 (per-process, per interval)**

```bash
$ pidstat -u 1        # CPU per process: %usr %system %wait (wait = waiting for CPU in run queue!)
$ pidstat -t -p PID 1 # per thread
$ pidstat -w 1        # cswch/s (voluntary) nvcswch/s (involuntary) context switches
$ pidstat -d 1        # disk read/write per process
$ pidstat -r 1        # minflt/s majflt/s RSS
```

## The scheduler

The Linux scheduler decides which runnable task runs on which CPU. For normal tasks it was **CFS** (Completely Fair Scheduler, 2.6.23–6.5), replaced by **EEVDF** in 6.6. Both aim to give each task CPU time in proportion to its weight (from its nice value; each nice step ≈ 10% change in share). They track per-task "virtual runtime" in a red-black tree and pick the task that has had the least. Real-time classes (`SCHED_FIFO`, `SCHED_RR`, via `chrt`) always beat normal tasks; misused, they can starve the system. Each CPU has its own run queue; the kernel load-balances between them, respecting NUMA and cache topology.

**Context switch**: saving one task's registers and loading another's. Cheap in isolation (microseconds) but costs cache and TLB warmth; hundreds of thousands per second usually means too many threads contending.

## CPU throttling in containers

A cgroup CPU limit (`cpu.max` = quota/period, e.g. 100000/100000 = 1 CPU) is enforced per 100 ms period. A multi-threaded app can burn its whole quota in the first 20 ms across 5 threads, then sit throttled for 80 ms — causing latency spikes while average CPU looks low. Check `cat /sys/fs/cgroup/<cg>/cpu.stat`: rising `nr_throttled` and `throttled_usec`. This is a favourite senior-level Kubernetes question.

### Deep dive: why a CPU quota causes latency spikes

```mermaid
gantt
    dateFormat  X
    axisFormat  %L ms
    title cpu.max = 200000 100000 (2 CPUs) with 8 busy threads
    section Period 1
    8 threads run, quota used up    :a1, 0, 25
    THROTTLED - requests wait       :crit, a2, 25, 100
    section Period 2
    8 threads run, quota used up    :b1, 100, 125
    THROTTLED - requests wait       :crit, b2, 125, 200
```

Average CPU looks like "2 CPUs used out of 2 allowed", but every request that arrives during the red window waits up to 75 ms. That is the classic "p99 is bad, CPU is below limit" Kubernetes incident. Check `nr_throttled` / `throttled_usec` in `cpu.stat`.

> [!IMPORTANT]
> **Interview check — chapter 10**
>
> **Q: Load is 40 on a 16-core box but CPU is 70% idle. What's going on?** Load counts D-state tasks. Many tasks are blocked on I/O: a slow or failing disk, saturated storage, or a hung NFS/network filesystem. Confirm with `vmstat 1` (high `b`), `ps -eo stat,pid,wchan:30,cmd | awk '$1~/D/'` (wchan shows the kernel function they're waiting in), `cat /proc/PID/stack`, `iostat -x 1` and `mount | grep nfs`.
>
> **Q: What is iowait and why can it mislead?** Time a CPU was idle while there was outstanding I/O. It says the CPU had nothing else to do, not how busy the disk is. A CPU-busy system can hide heavy I/O (iowait near 0), and a single-threaded fsync loop on a 64-core box shows tiny iowait. Use iostat/PSI io for the disk truth.

---

[← Previous](09-memory.md) · [Index](README.md) · [Next →](11-storage-and-io.md)
