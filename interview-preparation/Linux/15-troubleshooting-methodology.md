# 15 · Troubleshooting like a senior SRE

[← Previous](14-containers-namespaces-cgroups.md) · [Index](README.md) · [Next →](16-bash-scripting.md)

## Start from zero: how to think about performance problems

Every system is a set of **resources** (CPUs, memory, disks, network links, but also locks, thread pools and connection pools) that requests pass through. Three questions describe any resource — the **USE method**:

- **Utilization**: what fraction of the time is it busy? A supermarket checkout that is busy 80% of the day.
- **Saturation**: is work queuing because it's busy? The line of shoppers waiting. Saturation is what users feel as slowness.
- **Errors**: is it failing? The card reader that rejects payments.

**Why queues explode near 100%.** When a resource's utilization goes from 50% to 90%, waiting time doesn't grow by half — it grows several times over, because random bursts pile up with no spare capacity to drain them. That's why a disk at 95% utilization can make an app 10× slower, and why SREs keep headroom.

**Latency vs throughput.** Latency is how long one request takes; throughput is how many requests finish per second. They're linked by **Little's law**: requests in the system = throughput × latency. If an API handles 1,000 requests/s at 50 ms each, about 50 requests are in flight at any moment — so a 40-thread pool is already a bottleneck.

**Averages lie; use percentiles.** An average of 100 ms can hide that 1 in 100 requests takes 3 seconds. p50 (median), p95 and p99 latency describe what real users experience, and tail latency (p99) is what most performance interviews focus on.

The method in this chapter is: find which resource is saturated or erroring (broad tools first), then drill into who is using it and why (specific tools), while mitigating user impact as early as possible.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Interviewers care less about the right command than about a **method**: form a hypothesis, choose the cheapest test that splits the possibilities, read the evidence, narrow, repeat — and say out loud what you're ruling out. Mitigate first (restore service), root-cause second.

## The USE method (Brendan Gregg)

For every resource — CPU, memory, disk, network, plus software resources like file descriptors, threads, connection pools — check **U**tilization (how busy), **S**aturation (queued work waiting), **E**rrors. Saturation is usually what hurts latency.

| Resource | Utilization | Saturation | Errors |
|---|---|---|---|
| CPU | `mpstat -P ALL` (us+sy), per CPU | vmstat `r` &gt; CPUs, pidstat `%wait`, PSI cpu, cgroup throttling | MCE in dmesg (rare) |
| Memory | `free` available, RSS | vmstat `si/so`, PSI memory, major faults, kswapd CPU | OOM kills in dmesg, allocation failures |
| Disk | `iostat -x` %util, throughput vs limit | `aqu-sz`, `await`, PSI io, D-state tasks | dmesg I/O errors, SMART |
| Network | `sar -n DEV 1` rx/tx vs link speed | Retransmits, socket queues, softirq drops (`/proc/net/softnet_stat`) | `ip -s link` errors/drops, `ethtool -S` |
| File descriptors | `ls /proc/PID/fd \| wc -l` vs limit | — | EMFILE "Too many open files" |

## The first 60 seconds on a slow box

#### Step-by-step: the first 60 seconds on a slow box

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
flowchart TD
    A["uptime<br/>load trend vs nproc"] --> B["dmesg -T | tail<br/>OOM, I/O errors, conntrack, hung tasks"]
    B --> C["vmstat 1<br/>r, b, si/so, wa, cs"]
    C --> D["mpstat -P ALL 1<br/>per-CPU, steal, softirq"]
    D --> E["pidstat 1<br/>which process"]
    E --> F["iostat -xz 1<br/>await, aqu-sz, util"]
    F --> G["free -m<br/>available"]
    G --> H["sar -n DEV 1<br/>NIC throughput"]
    H --> I["sar -n TCP,ETCP 1<br/>retransmits"]
    I --> J["top<br/>confirm the picture"]
    J --> K{"Which resource<br/>is saturated?"}
    K -->|CPU| L["perf top, flame graph,<br/>strace -c"]
    K -->|Memory| M["smaps, slabtop,<br/>PSI, OOM logs"]
    K -->|Disk| N["iotop, biolatency,<br/>lsof +L1"]
    K -->|Network| O["ss, nstat, tcpdump,<br/>conntrack"]
```

1. **uptime** — Load averages and trend. Rising 1-min vs 15-min = it's happening now. Compare to nproc.
2. **dmesg -T | tail** — Kernel errors: OOM kills, I/O errors, conntrack full, segfaults, hung tasks, NIC resets. Fast and often decisive.
3. **vmstat 1** — r vs CPU count (CPU saturation), b (blocked on I/O), si/so (swapping), wa, cs. One screen tells you which resource to chase.
4. **mpstat -P ALL 1** — Per-CPU balance: one hot CPU = single-threaded bottleneck or IRQ imbalance; high %steal = noisy neighbour; %soft = network.
5. **pidstat 1** — Which processes use the CPU, rolling (unlike ps). %wait column = time waiting for a CPU.
6. **iostat -xz 1** — Disk await, queue size, utilization, IOPS and throughput per device.
7. **free -m** — Available memory; is the page cache being squeezed?
8. **sar -n DEV 1** — Network throughput per interface vs link capacity; packet rates.
9. **sar -n TCP,ETCP 1** — active/s (outbound connects), passive/s (inbound accepts), retrans/s — retransmits mean network trouble or an overloaded peer.
10. **top** — Final overview; confirm what the previous steps showed. Now you have a hypothesis to drill into with strace, perf, lsof or tcpdump.

## sar: what happened at 3 a.m.?

The sysstat service records history every 10 minutes into `/var/log/sysstat` (or `/var/log/sa`). `sar -u -f /var/log/sysstat/sa18 -s 02:30:00 -e 03:30:00` shows CPU for that window yesterday; `-r` memory, `-b`/`-d` disk, `-n DEV`/`-n TCP,ETCP` network, `-q` load and run queue. Being able to look back is gold during postmortems.

## lsof: who has what open

**lsof**

```bash
$ sudo lsof -i :8080              # who uses port 8080
$ sudo lsof -p PID | wc -l        # fd count (compare to /proc/PID/limits)
$ sudo lsof /data                 # why can't I umount /data? (also: fuser -vm /data)
$ sudo lsof +L1                   # deleted but open files
$ sudo lsof -u app -a -i TCP      # user app's TCP sockets (-a = AND)
```

## perf and flame graphs: where is CPU going?

**perf**

```bash
$ sudo perf top                                   # live hottest functions, kernel + user
$ sudo perf record -F 99 -a -g -- sleep 30         # sample all CPUs, 99 Hz, with stacks
$ sudo perf report --stdio | head -50
# Flame graph: perf script | stackcollapse-perf.pl | flamegraph.pl > cpu.svg  (width = time on CPU)
$ sudo perf stat -p PID -- sleep 10                # cycles, instructions, IPC, cache-misses, context-switches
```

IPC (instructions per cycle) below ~1 usually means the CPU is stalled on memory (cache misses), not doing useful work — relevant for IC6 performance discussions.

## eBPF tools: safe production tracing

eBPF runs small verified programs inside the kernel at trace points with low overhead. The bcc / bpftrace tool collection answers questions nothing else can:

| Tool | Answers |
|---|---|
| `execsnoop` | Which short-lived processes are being spawned (a cron storm, a crash loop)? |
| `opensnoop` | Which files are opened, and which opens fail? |
| `biolatency`, `biosnoop` | Disk I/O latency histogram; per-I/O detail |
| `ext4slower`/`xfsslower` | Filesystem operations slower than N ms |
| `tcpconnect`, `tcpaccept`, `tcpretrans`, `tcplife` | Connections made/accepted, retransmits with addresses, connection lifetimes |
| `runqlat` | How long tasks wait in the run queue (scheduler latency) |
| `offcputime` | Where threads are blocked (not on CPU) |
| `oomkill`, `memleak` | OOM events with context; outstanding allocations |

One-liner example: `sudo bpftrace -e 'tracepoint:syscalls:sys_enter_openat { printf("%s %s\n", comm, str(args->filename)); }'`

### Deep dive: a troubleshooting decision tree

```mermaid
flowchart TD
    S["Symptom: slow / errors"] --> Q1{"One host or many?"}
    Q1 -->|many| SH["Shared dependency or deploy?<br/>check change log, DB, DNS, LB, network"]
    Q1 -->|one| Q2{"vmstat: r > nproc?"}
    Q2 -->|yes| CPU["CPU saturation -> pidstat, perf top,<br/>check throttling and steal"]
    Q2 -->|no| Q3{"si/so > 0 or avail low?"}
    Q3 -->|yes| MEM["Memory pressure -> top by RSS, OOM logs,<br/>PSI memory, leaks"]
    Q3 -->|no| Q4{"b high, wa high, D tasks?"}
    Q4 -->|yes| DSK["I/O -> iostat await, iotop, NFS,<br/>disk errors in dmesg"]
    Q4 -->|no| Q5{"retransmits, drops, queue overflows?"}
    Q5 -->|yes| NET["Network -> ss, nstat, conntrack,<br/>tcpdump both ends"]
    Q5 -->|no| APP["Application-level: locks, GC, thread pools,<br/>downstream latency -> strace, profiler, traces"]
```

---

[← Previous](14-containers-namespaces-cgroups.md) · [Index](README.md) · [Next →](16-bash-scripting.md)
