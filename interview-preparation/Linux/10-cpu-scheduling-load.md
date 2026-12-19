# 10 · CPU, scheduling and load average

[← Previous](09-memory.md) · [Index](README.md) · [Next →](11-storage-and-io.md)

## Start from zero: what a CPU does and what "CPU usage" means

A **CPU core** executes one stream of instructions at a time, billions of instructions per second. A server has many cores (8, 64, 192), and with **hyper-threading** (SMT) each physical core presents itself as two logical CPUs that share its execution units. `nproc` counts logical CPUs; `lscpu` shows sockets, cores per socket and threads per core.

**CPU usage is a measure of time.** At every timer tick the kernel notes what each CPU was doing: running user code, running kernel code, idle, waiting for interrupts… "70% CPU" means that during the measurement interval, the CPU spent 70% of its time running something rather than idling. It doesn't say how much useful work got done (a CPU stalled waiting for RAM still counts as busy).

**The scheduler's job.** At any moment there are more threads that want to run than there are CPUs. The scheduler keeps, per CPU, a **run queue** of runnable threads and decides which one runs next and for how long. Its goals conflict: fairness (everyone gets a share), responsiveness (interactive and latency-sensitive work runs quickly), throughput (keep CPUs busy, avoid excessive switching) and priority (more important work goes first). **Priorities** are how you tell the scheduler what matters more.

## Priorities explained, from zero

Linux has **two families of scheduling**, and the kernel combines them into one priority scale of **140 levels**, numbered 0 to 139 internally, where **a lower number means higher priority**:

<p align="center"><img src="assets/08-linux-priority-scale.svg" alt="Linux priority scale" width="760"></p>

*Figure: One scale, two families. Real-time levels (0–99) are strict: a runnable real-time task always beats every normal task. Normal levels (100–139) are proportional shares: a lower nice gets a bigger share, but never starves the others.*

### Family 1: normal tasks (almost everything)

Web servers, databases, your shell — everything is a normal task unless someone changed it. Their importance is set by the **nice value**, from **−20** (least "nice" to others, highest priority) to **+19** (nicest, lowest priority); the default is 0. That's 40 levels, mapped to internal priorities 100–139 (internal = 120 + nice).

For normal tasks, priority is **not** "who goes first". It's **what share of CPU time each gets when they compete**. Each nice level has a weight; nice 0 = 1024, and each step changes the weight by about 1.25×, so one nice step ≈ 10% more or less CPU relative to a competitor:

| nice | −20 | −10 | −5 | 0 | +5 | +10 | +19 |
|---|---|---|---|---|---|---|---|
| weight | 88761 | 9548 | 3121 | 1024 | 335 | 110 | 15 |

**Worked example:** two CPU-hungry processes on one CPU, one at nice 0 (weight 1024) and one at nice 5 (weight 335). Shares: 1024 ÷ (1024+335) ≈ **75%** and 335 ÷ 1359 ≈ **25%**. If the nice-0 process goes idle, the nice-5 one gets 100% — nice never wastes CPU. Even nice +19 versus nice −20 still gets a sliver (15 vs 88761), so normal tasks never starve completely.

Two extra normal policies: **SCHED_BATCH** (same as normal but treated as non-interactive, so it is preempted less — good for batch jobs) and **SCHED_IDLE** (weight 3, even below nice 19: only runs when nothing else wants the CPU).

### Family 2: real-time tasks (rare, powerful, dangerous)

Real-time policies are for work that must run *immediately*: audio processing, industrial control, some network packet processing, the kernel's own watchdog threads. They use a separate **real-time priority** from **1 (lowest) to 99 (highest)** — note the direction is the opposite of nice. Internally rtprio 99 becomes 0 and rtprio 1 becomes 98.

- **SCHED_FIFO**: the highest-priority runnable FIFO task runs until it blocks, yields, or a higher-priority real-time task arrives. No time slice at all — a FIFO task in an infinite loop owns that CPU.
- **SCHED_RR**: like FIFO, but tasks of the *same* priority take turns with a time slice (100 ms by default, `/proc/sys/kernel/sched_rr_timeslice_ms`).
- **SCHED_DEADLINE**: the strongest class. A task declares "I need *runtime* R of CPU in every *period* P, finished by *deadline* D", the kernel admits it only if that is feasible, then guarantees it. Runs before all FIFO/RR tasks.

**Safety net:** by default real-time tasks may use only 950,000 µs of every 1,000,000 µs (`kernel.sched_rt_runtime_us` / `sched_rt_period_us`), leaving 5% for normal tasks so a runaway real-time loop doesn't make the box completely unreachable. Setting real-time priority needs root or `CAP_SYS_NICE`.

### Seeing and changing priorities

**Inspect and set**

```bash
$ ps -eo pid,cls,rtprio,ni,comm | head        # CLS: TS=normal, B=batch, IDL=idle, FF=FIFO, RR, DLN=deadline
$ chrt -p $(pgrep -o chronyd)                 # policy and rt priority of one process
$ nice -n 10 ./backup.sh                      # start with lower priority
$ renice -n 5 -p 4410                         # change a running process (only root can lower nice)
$ sudo chrt -f 50 ./latency-critical          # SCHED_FIFO at rt priority 50
$ chrt -i 0 ./scavenger                       # SCHED_IDLE
$ chrt -m                                     # valid priority range for each policy
```

**ps -eo pid,cls,rtprio,ni,comm (examples)**

```text
    PID CLS RTPRIO  NI COMMAND
      1 TS       -   0 systemd           # normal, nice 0  → top PR 20
     19 FF      99   - migration/0       # kernel thread, FIFO rt 99 → top PR rt
    812 TS       -  10 backup.sh         # niced       → top PR 30
   1402 TS       - -10 mysqld            # boosted     → top PR 10
   2210 IDL      -   0 scavenger         # SCHED_IDLE
   3101 FF      50   - latency-critical  # → top PR -51
```

### Gotchas interviewers like

- **Nice works only between competitors in the same group.** Services under systemd and containers under Kubernetes live in separate cgroups; between cgroups, `cpu.weight` (1–10000, default 100) decides the split, not nice. A nice −20 process in a low-weight container still loses to a nice +19 process in a high-weight one. Desktop kernels may also enable "autogroup", grouping by session for the same reason.
- **Nice doesn't cap anything.** On an idle machine a nice 19 process still gets 100% CPU. To cap usage use a cgroup quota (`cpu.max`).
- **Real-time is not "faster".** It just runs first. A busy real-time task can starve the kernel threads and services that keep the machine healthy.
- **I/O has separate priorities.** `ionice` sets an I/O class — real-time, best-effort (levels 0–7, derived from nice by default) or idle — honoured by I/O schedulers that support priorities (BFQ, partly mq-deadline), but ignored with the `none` scheduler common on NVMe.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## What load average really is

Load average is an exponentially damped moving average of the number of tasks that are **runnable (R) plus in uninterruptible sleep (D)**, over 1, 5 and 15 minutes. It is *not* a CPU percentage. Linux is unusual in counting D-state — so load can be high on an idle CPU if many tasks wait on disk or a hung NFS mount.

<p align="center"><img src="assets/09-run-queue-and-load-average.svg" alt="Run queue and CPUs" width="760"></p>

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
